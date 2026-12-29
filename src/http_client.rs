//! Pure-Rust HTTP/1.1 client over `std::net::TcpStream`.
//!
//! Zero external crates are used. Plain `http://` uses `TcpStream` directly.
//! Because Rust's standard library does not include TLS, `https://` requests
//! optionally delegate *only* the encrypted byte pipe to the system `openssl s_client`
//! binary (with strict certificate verification enabled via `-verify_return_error`),
//! while all HTTP/1.1 framing, chunked decoding, headers, and redirects stay 100% pure Rust.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::process::{Command, Stdio};
use std::time::Duration;

use crate::url::ParsedUrl;

/// HTTP client configuration.
#[derive(Debug, Clone)]
pub struct HttpConfig {
    pub user_agent: String,
    pub timeout: Duration,
    pub max_body_bytes: usize,
    pub max_redirects: usize,
    pub enable_openssl_tls: bool,
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            user_agent: "CairnBot/0.1 (+https://github.com/kunalbuddhewar0235-sudo/cairn-search)".to_string(),
            timeout: Duration::from_secs(10),
            max_body_bytes: 2 * 1024 * 1024,
            max_redirects: 5,
            enable_openssl_tls: true,
        }
    }
}

/// Decoded HTTP response after following redirects.
#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub final_url: ParsedUrl,
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn is_html(&self) -> bool {
        let ct = self.content_type.to_ascii_lowercase();
        ct.is_empty() || ct.contains("text/html") || ct.contains("application/xhtml+xml")
    }

    pub fn is_text(&self) -> bool {
        let ct = self.content_type.to_ascii_lowercase();
        self.is_html() || ct.contains("text/plain")
    }

    pub fn text_lossy(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

/// Perform an HTTP/HTTPS GET request, following standard redirects.
pub fn fetch(url: &ParsedUrl, config: &HttpConfig) -> Result<HttpResponse, String> {
    let mut current = url.clone();
    for _hop in 0..=config.max_redirects {
        let request = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: {}\r\nAccept: text/html,text/plain;q=0.9,*/*;q=0.1\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n",
            current.request_target(),
            current.host_header(),
            config.user_agent
        );

        let raw = if current.scheme == "https" {
            if !config.enable_openssl_tls {
                return Err("HTTPS requested but OpenSSL TLS bridge is disabled".to_string());
            }
            send_https_via_openssl(&current, request.as_bytes(), config)?
        } else {
            send_http_tcp(&current, request.as_bytes(), config)?
        };

        let (status, headers, body) = parse_http_response(&raw, config.max_body_bytes)?;

        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            if let Some(loc) = find_header(&headers, "location") {
                if let Some(next) = current.resolve(loc) {
                    current = next;
                    continue;
                }
            }
        }

        let content_type = find_header(&headers, "content-type")
            .unwrap_or("")
            .to_string();

        return Ok(HttpResponse {
            final_url: current,
            status,
            content_type,
            body,
        });
    }

    Err(format!("exceeded max redirects ({})", config.max_redirects))
}

fn send_http_tcp(url: &ParsedUrl, request: &[u8], config: &HttpConfig) -> Result<Vec<u8>, String> {
    let host_unbracketed = url.host.trim_start_matches('[').trim_end_matches(']');
    let addr = (host_unbracketed, url.port)
        .to_socket_addrs()
        .map_err(|e| format!("DNS resolution failed for {}: {e}", url.host))?
        .next()
        .ok_or_else(|| format!("no socket address found for {}", url.host))?;

    let mut stream = TcpStream::connect_timeout(&addr, config.timeout)
        .map_err(|e| format!("connect failed for {}: {e}", url.origin()))?;
    let _ = stream.set_read_timeout(Some(config.timeout));
    let _ = stream.set_write_timeout(Some(config.timeout));

    stream
        .write_all(request)
        .map_err(|e| format!("write failed for {}: {e}", url.origin()))?;
    stream
        .flush()
        .map_err(|e| format!("flush failed for {}: {e}", url.origin()))?;

    read_capped(&mut stream, config.max_body_bytes + 64 * 1024)
}

fn send_https_via_openssl(
    url: &ParsedUrl,
    request: &[u8],
    config: &HttpConfig,
) -> Result<Vec<u8>, String> {
    let target = format!("{}:{}", url.host, url.port);
    let mut child = Command::new("openssl")
        .args([
            "s_client",
            "-quiet",
            "-verify_return_error",
            "-connect",
            &target,
            "-servername",
            url.host.trim_start_matches('[').trim_end_matches(']'),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("HTTPS requires system openssl binary (failed to spawn): {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(request)
            .map_err(|e| format!("TLS write failed for {}: {e}", url.origin()))?;
        let _ = stdin.flush();
    }

    let mut buf = Vec::new();
    if let Some(mut stdout) = child.stdout.take() {
        buf = read_capped(&mut stdout, config.max_body_bytes + 64 * 1024)?;
    }

    let status = child
        .wait()
        .map_err(|e| format!("openssl wait failed: {e}"))?;
    if buf.is_empty() && !status.success() {
        let mut stderr_buf = String::new();
        if let Some(mut stderr) = child.stderr.take() {
            let _ = stderr.read_to_string(&mut stderr_buf);
        }
        return Err(format!(
            "TLS connection failed for {}: {}",
            url.origin(),
            stderr_buf.trim()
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
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                if out.is_empty() {
                    return Err(format!("read timed out: {e}"));
                }
                break;
            }
            Err(e) => return Err(format!("read failed: {e}")),
        }
    }
    Ok(out)
}

/// Parse HTTP/1.x status line, headers, and body (handles `Transfer-Encoding: chunked`).
pub fn parse_http_response(
    raw: &[u8],
    max_body_bytes: usize,
) -> Result<(u16, Vec<(String, String)>, Vec<u8>), String> {
    let (header_end, sep_len) = find_header_end(raw)
        .ok_or_else(|| "malformed HTTP response: missing header terminator".to_string())?;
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
    } else if let Some(cl) = find_header(&headers, "content-length").and_then(|v| v.parse::<usize>().ok()) {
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
        let end = (pos + chunk_len).min(input.len());
        let remaining = max_bytes.saturating_sub(out.len());
        let take = (end - pos).min(remaining);
        out.extend_from_slice(&input[pos..pos + take]);
        if out.len() >= max_bytes {
            break;
        }
        pos = (pos + chunk_len + 2).min(input.len());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_chunked_response() {
        let raw = b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nHello\r\n7\r\n World!\r\n0\r\n\r\n";
        let (status, headers, body) = parse_http_response(raw, 1024).unwrap();
        assert_eq!(status, 200);
        assert_eq!(find_header(&headers, "content-type"), Some("text/html"));
        assert_eq!(String::from_utf8(body).unwrap(), "Hello World!");
    }
}
