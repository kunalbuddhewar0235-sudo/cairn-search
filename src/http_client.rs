//! Pure-Rust HTTP/1.1 client with optional built-in `rustls` TLS 1.3/1.2 transport
//! (`--features rustls-tls`, zero OpenSSL subprocess required).
//!
//! When built without `rustls-tls` (default zero-dependency build), plain `http://`
//! uses `std::net::TcpStream` directly and `https://` falls back to a deadline-enforced
//! system `openssl s_client -verify_return_error` pipe.

use std::collections::HashSet;
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
#[cfg(not(feature = "rustls-tls"))]
use std::process::{Command, Stdio};
#[cfg(not(feature = "rustls-tls"))]
use std::thread;
use std::time::Duration;
#[cfg(not(feature = "rustls-tls"))]
use std::time::Instant;

use crate::url::ParsedUrl;

const MAX_HEADER_BYTES: usize = 64 * 1024;

/// HTTP client configuration.
#[derive(Debug, Clone)]
pub struct HttpConfig {
    pub user_agent: String,
    pub timeout: Duration,
    pub max_body_bytes: usize,
    pub max_redirects: usize,
    pub enable_openssl_tls: bool,
    /// When true, refuse connections to loopback, private, link-local, or unspecified IPs.
    pub block_private_ips: bool,
    /// Optional custom request headers (e.g. `X-Subscription-Token` for Brave Search API).
    pub extra_headers: Vec<(String, String)>,
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            user_agent: "CairnBot/0.2 (+https://github.com/kunalbuddhewar0235-sudo/cairn-search)"
                .to_string(),
            timeout: Duration::from_secs(10),
            max_body_bytes: 2 * 1024 * 1024,
            max_redirects: 5,
            enable_openssl_tls: true,
            block_private_ips: false,
            extra_headers: Vec::new(),
        }
    }
}

/// Optional conditional-GET validators (`ETag` / `Last-Modified`).
#[derive(Debug, Clone, Default)]
pub struct ConditionalHeaders {
    pub if_none_match: Option<String>,
    pub if_modified_since: Option<String>,
}

/// Decoded HTTP response after following redirects.
#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub final_url: ParsedUrl,
    pub status: u16,
    pub content_type: String,
    pub etag: Option<String>,
    pub last_modified: Option<String>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn is_html(&self) -> bool {
        let ct = self.content_type.to_ascii_lowercase();
        ct.is_empty() || ct.contains("text/html") || ct.contains("application/xhtml+xml")
    }

    pub fn is_text(&self) -> bool {
        let ct = self.content_type.to_ascii_lowercase();
        self.is_html() || ct.contains("text/plain") || ct.contains("xml")
    }

    pub fn text_lossy(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

/// Return true if `ip` is loopback, RFC 1918 private, link-local, multicast, or unspecified.
pub fn is_private_or_local_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let octets = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_unspecified()
                || v4.is_multicast()
                || (octets[0] == 100 && (64..=127).contains(&octets[1]))
        }
        IpAddr::V6(v6) => {
            let seg0 = v6.segments()[0];
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (seg0 & 0xfe00) == 0xfc00
                || (seg0 & 0xffc0) == 0xfe80
                || v6
                    .to_ipv4_mapped()
                    .is_some_and(|v4| is_private_or_local_ip(IpAddr::V4(v4)))
        }
    }
}

/// Perform an HTTP/HTTPS GET request, following standard redirects safely.
pub fn fetch(url: &ParsedUrl, config: &HttpConfig) -> Result<HttpResponse, String> {
    fetch_conditional(url, config, &ConditionalHeaders::default())
}

/// Perform an HTTP/HTTPS GET request with optional `If-None-Match` / `If-Modified-Since`.
pub fn fetch_conditional(
    url: &ParsedUrl,
    config: &HttpConfig,
    cond: &ConditionalHeaders,
) -> Result<HttpResponse, String> {
    let mut current = url.clone();
    let mut visited_hops = HashSet::new();
    visited_hops.insert(current.canonical());

    for _hop in 0..=config.max_redirects {
        let host_unbracketed = current.host.trim_start_matches('[').trim_end_matches(']');
        let addrs: Vec<_> = (host_unbracketed, current.port)
            .to_socket_addrs()
            .map_err(|e| format!("DNS resolution failed for {}: {e}", current.host))?
            .collect();
        let addr = addrs
            .into_iter()
            .find(|a| !config.block_private_ips || !is_private_or_local_ip(a.ip()))
            .ok_or_else(|| {
                if config.block_private_ips {
                    format!(
                        "refusing to connect to private/local host {}",
                        current.origin()
                    )
                } else {
                    format!("no socket address found for {}", current.host)
                }
            })?;

        let mut extra_headers = String::new();
        for (k, v) in &config.extra_headers {
            let k_ok = !k.is_empty() && !k.bytes().any(|b| b <= 0x20 || b == b':' || b >= 0x7f);
            let v_ok = !v.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0);
            if k_ok && v_ok {
                extra_headers.push_str(&format!("{k}: {v}\r\n"));
            }
        }
        if let Some(etag) = &cond.if_none_match {
            extra_headers.push_str(&format!("If-None-Match: {}\r\n", etag.trim()));
        }
        if let Some(lm) = &cond.if_modified_since {
            extra_headers.push_str(&format!("If-Modified-Since: {}\r\n", lm.trim()));
        }

        let request = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: {}\r\nAccept: text/html,text/plain,application/xml;q=0.9,*/*;q=0.1\r\nAccept-Encoding: identity\r\n{extra_headers}Connection: close\r\n\r\n",
            current.request_target(),
            current.host_header(),
            config.user_agent
        );

        let raw = if current.scheme == "https" {
            send_https(&current, addr, request.as_bytes(), config)?
        } else {
            send_http_tcp(&current, addr, request.as_bytes(), config)?
        };

        let (status, headers, body) = parse_http_response(&raw, config.max_body_bytes)?;

        if matches!(status, 301 | 302 | 303 | 307 | 308)
            && let Some(loc) = find_header(&headers, "location")
            && let Some(next) = current.resolve(loc)
        {
            if current.scheme == "https" && next.scheme == "http" {
                return Err(format!(
                    "refusing insecure HTTPS->HTTP redirect downgrade to {}",
                    next.origin()
                ));
            }
            if !visited_hops.insert(next.canonical()) {
                return Err(format!("redirect loop detected at {}", next.canonical()));
            }
            current = next;
            continue;
        }

        let content_type = find_header(&headers, "content-type")
            .unwrap_or("")
            .to_string();
        let etag = find_header(&headers, "etag").map(str::to_string);
        let last_modified = find_header(&headers, "last-modified").map(str::to_string);

        return Ok(HttpResponse {
            final_url: current,
            status,
            content_type,
            etag,
            last_modified,
            body,
        });
    }

    Err(format!("exceeded max redirects ({})", config.max_redirects))
}

fn send_http_tcp(
    url: &ParsedUrl,
    addr: SocketAddr,
    request: &[u8],
    config: &HttpConfig,
) -> Result<Vec<u8>, String> {
    let mut stream = TcpStream::connect_timeout(&addr, config.timeout)
        .map_err(|e| format!("connect failed for {}: {e}", url.origin()))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(config.timeout));
    let _ = stream.set_write_timeout(Some(config.timeout));

    stream
        .write_all(request)
        .map_err(|e| format!("write failed for {}: {e}", url.origin()))?;
    stream
        .flush()
        .map_err(|e| format!("flush failed for {}: {e}", url.origin()))?;

    read_capped(&mut stream, config.max_body_bytes + MAX_HEADER_BYTES)
}

#[cfg(feature = "rustls-tls")]
fn send_https(
    url: &ParsedUrl,
    addr: SocketAddr,
    request: &[u8],
    config: &HttpConfig,
) -> Result<Vec<u8>, String> {
    use rustls::pki_types::ServerName;
    use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
    use std::sync::{Arc, OnceLock};

    static TLS_CONFIG: OnceLock<Arc<ClientConfig>> = OnceLock::new();
    let tls_cfg = TLS_CONFIG.get_or_init(|| {
        let mut root_store = RootCertStore::empty();
        root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        Arc::new(
            ClientConfig::builder_with_provider(Arc::new(
                rustls::crypto::aws_lc_rs::default_provider(),
            ))
            .with_safe_default_protocol_versions()
            .expect("default TLS protocol versions should be valid")
            .with_root_certificates(root_store)
            .with_no_client_auth(),
        )
    });

    let sni = url
        .host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_string();
    let server_name = ServerName::try_from(sni.clone())
        .map_err(|e| format!("invalid TLS server name '{sni}': {e}"))?;

    let tcp = TcpStream::connect_timeout(&addr, config.timeout)
        .map_err(|e| format!("TLS connect failed for {}: {e}", url.origin()))?;
    let _ = tcp.set_nodelay(true);
    let _ = tcp.set_read_timeout(Some(config.timeout));
    let _ = tcp.set_write_timeout(Some(config.timeout));

    let conn = ClientConnection::new(Arc::clone(tls_cfg), server_name)
        .map_err(|e| format!("TLS init failed for {}: {e}", url.origin()))?;
    let mut tls = StreamOwned::new(conn, tcp);

    tls.write_all(request)
        .map_err(|e| format!("TLS write failed for {}: {e}", url.origin()))?;
    let _ = tls.flush();

    read_capped(&mut tls, config.max_body_bytes + MAX_HEADER_BYTES)
}

#[cfg(not(feature = "rustls-tls"))]
fn send_https(
    url: &ParsedUrl,
    addr: SocketAddr,
    request: &[u8],
    config: &HttpConfig,
) -> Result<Vec<u8>, String> {
    if !config.enable_openssl_tls {
        return Err("HTTPS requested but TLS bridge is disabled (build with --features rustls-tls for built-in TLS)".to_string());
    }
    send_https_via_openssl(url, addr.ip(), request, config)
}

#[cfg(not(feature = "rustls-tls"))]
fn send_https_via_openssl(
    url: &ParsedUrl,
    resolved_ip: IpAddr,
    request: &[u8],
    config: &HttpConfig,
) -> Result<Vec<u8>, String> {
    let ip_connect = match resolved_ip {
        IpAddr::V4(v4) => format!("{v4}:{}", url.port),
        IpAddr::V6(v6) => format!("[{v6}]:{}", url.port),
    };
    let sni_host = url.host.trim_start_matches('[').trim_end_matches(']');
    let mut child = Command::new("openssl")
        .args([
            "s_client",
            "-quiet",
            "-verify_return_error",
            "-connect",
            &ip_connect,
            "-servername",
            sni_host,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            format!("HTTPS requires system openssl binary (or --features rustls-tls): {e}")
        })?;

    let req_bytes = request.to_vec();
    let max_total = config.max_body_bytes + MAX_HEADER_BYTES;

    let stdin_handle = child.stdin.take().map(|mut stdin| {
        thread::spawn(move || {
            let _ = stdin.write_all(&req_bytes);
            let _ = stdin.flush();
        })
    });
    let stdout_handle = child
        .stdout
        .take()
        .map(|mut stdout| thread::spawn(move || read_capped(&mut stdout, max_total)));
    let stderr_handle = child.stderr.take().map(|mut stderr| {
        thread::spawn(move || {
            let mut buf = [0u8; 4096];
            let n = stderr.read(&mut buf).unwrap_or(0);
            String::from_utf8_lossy(&buf[..n]).into_owned()
        })
    });

    let deadline = Instant::now() + config.timeout;
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                thread::sleep(Duration::from_millis(15));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("openssl wait failed: {e}"));
            }
        }
    };

    if let Some(h) = stdin_handle {
        let _ = h.join();
    }
    let buf_res = match stdout_handle {
        Some(h) => h
            .join()
            .unwrap_or_else(|_| Err("TLS reader thread panicked".to_string())),
        None => Ok(Vec::new()),
    };
    let stderr_text = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if timed_out {
        return Err(format!(
            "TLS request timed out after {} ms for {}",
            config.timeout.as_millis(),
            url.origin()
        ));
    }

    let buf = buf_res?;
    let succeeded = status.is_some_and(|s| s.success());
    if buf.is_empty() && !succeeded {
        return Err(format!(
            "TLS connection failed for {}: {}",
            url.origin(),
            stderr_text.trim()
        ));
    }
    Ok(buf)
}

fn read_capped<R: Read>(reader: &mut R, max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let remaining = max_bytes.saturating_sub(out.len());
                if remaining == 0 {
                    break;
                }
                let take = n.min(remaining);
                out.extend_from_slice(&chunk[..take]);
                if take < n {
                    break;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut
                    || e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                if out.is_empty() {
                    return Err(format!("read interrupted/timed out: {e}"));
                }
                break;
            }
            Err(e) => return Err(format!("read failed: {e}")),
        }
    }
    Ok(out)
}

/// Parsed HTTP status code, header pairs, and decoded body bytes.
pub type ParsedHttpResponse = (u16, Vec<(String, String)>, Vec<u8>);

/// Parse HTTP/1.x status line, headers, and body (handles `Transfer-Encoding: chunked`).
pub fn parse_http_response(
    raw: &[u8],
    max_body_bytes: usize,
) -> Result<ParsedHttpResponse, String> {
    let (header_end, sep_len) = find_header_end(raw)
        .ok_or_else(|| "malformed HTTP response: missing header terminator".to_string())?;
    if header_end > MAX_HEADER_BYTES {
        return Err("HTTP response headers exceeded maximum allowed size".to_string());
    }
    let header_str = std::str::from_utf8(&raw[..header_end])
        .map_err(|_| "malformed HTTP response: invalid UTF-8 headers".to_string())?;

    let mut lines = header_str.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| "malformed HTTP response: empty status line".to_string())?;
    let mut status_parts = status_line.split_whitespace();
    let _http_ver = status_parts.next();
    let status = status_parts
        .next()
        .ok_or_else(|| format!("malformed HTTP status line: {status_line}"))?
        .parse::<u16>()
        .map_err(|_| format!("invalid HTTP status code: {status_line}"))?;

    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }

    let body_raw = &raw[header_end + sep_len..];
    let is_chunked = find_header(&headers, "transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));

    let mut body = if is_chunked {
        decode_chunked(body_raw, max_body_bytes)?
    } else if let Some(cl) =
        find_header(&headers, "content-length").and_then(|v| v.parse::<usize>().ok())
    {
        let take = cl.min(body_raw.len()).min(max_body_bytes);
        body_raw[..take].to_vec()
    } else {
        let take = body_raw.len().min(max_body_bytes);
        body_raw[..take].to_vec()
    };
    body.truncate(max_body_bytes);
    Ok((status, headers, body))
}

fn find_header_end(raw: &[u8]) -> Option<(usize, usize)> {
    for i in 0..raw.len() {
        if raw[i..].starts_with(b"\r\n\r\n") {
            return Some((i, 4));
        }
        if raw[i..].starts_with(b"\n\n") {
            return Some((i, 2));
        }
    }
    None
}

fn find_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

/// Decode HTTP/1.1 `Transfer-Encoding: chunked` payloads.
pub fn decode_chunked(input: &[u8], max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < input.len() {
        let Some(rel_end) = input[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = std::str::from_utf8(&input[pos..pos + rel_end])
            .map_err(|_| "invalid chunk size line".to_string())?;
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len =
            usize::from_str_radix(hex, 16).map_err(|_| format!("invalid chunk size: {hex}"))?;
        pos += rel_end + 2;
        if chunk_len == 0 {
            break;
        }
        let end = pos.saturating_add(chunk_len).min(input.len());
        let remaining = max_bytes.saturating_sub(out.len());
        let take = (end - pos).min(remaining);
        out.extend_from_slice(&input[pos..pos + take]);
        if out.len() >= max_bytes {
            break;
        }
        pos = pos
            .saturating_add(chunk_len)
            .saturating_add(2)
            .min(input.len());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;

    #[test]
    fn parses_chunked_response() {
        let raw = b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nHello\r\n7\r\n World!\r\n0\r\n\r\n";
        let (status, headers, body) = parse_http_response(raw, 1024).unwrap();
        assert_eq!(status, 200);
        assert_eq!(find_header(&headers, "content-type"), Some("text/html"));
        assert_eq!(String::from_utf8(body).unwrap(), "Hello World!");
    }

    #[test]
    fn private_ip_detection_blocks_ssrf_ranges() {
        assert!(is_private_or_local_ip(IpAddr::V4(Ipv4Addr::new(
            127, 0, 0, 1
        ))));
        assert!(is_private_or_local_ip(IpAddr::V4(Ipv4Addr::new(
            169, 254, 169, 254
        ))));
        assert!(is_private_or_local_ip(IpAddr::V4(Ipv4Addr::new(
            10, 0, 0, 5
        ))));
        assert!(is_private_or_local_ip(IpAddr::V4(Ipv4Addr::new(
            192, 168, 1, 1
        ))));
        assert!(!is_private_or_local_ip(IpAddr::V4(Ipv4Addr::new(
            93, 184, 216, 34
        ))));
    }
}
