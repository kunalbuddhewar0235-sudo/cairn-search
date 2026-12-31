//! Pure-Rust URL parsing, relative resolution, canonicalization, and percent-coding.

use std::fmt;

/// Parsed HTTP/HTTPS URL normalized for crawling and deduplication.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ParsedUrl {
    pub scheme: String,
    pub host: String,
    pub port: u16,
    pub path: String,
    pub query: Option<String>,
}

impl ParsedUrl {
    /// Parse an absolute HTTP or HTTPS URL.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
            return Err("control character in URL".to_string());
        }
        let (scheme, rest) = if let Some(r) = trimmed.strip_prefix("http://") {
            ("http".to_string(), r)
        } else if let Some(r) = trimmed.strip_prefix("https://") {
            ("https".to_string(), r)
        } else if let Some((s, _)) = trimmed.split_once("://") {
            if s.eq_ignore_ascii_case("http") {
                ("http".to_string(), &trimmed[7..])
            } else if s.eq_ignore_ascii_case("https") {
                ("https".to_string(), &trimmed[8..])
            } else {
                return Err(format!("unsupported URL scheme: {s}"));
            }
        } else {
            return Err(format!(
                "missing http:// or https:// scheme in URL: {trimmed}"
            ));
        };

        // Strip fragment (#...)
        let no_frag = rest.split('#').next().unwrap_or(rest);

        // Split authority from path/query
        let (authority, path_and_query) = match no_frag.find(['/', '?']) {
            Some(idx) => (&no_frag[..idx], &no_frag[idx..]),
            None => (no_frag, "/"),
        };

        if authority.is_empty() {
            return Err(format!("empty host in URL: {trimmed}"));
        }

        // Ignore userinfo if present (user:pass@host)
        let host_port = authority.rsplit('@').next().unwrap_or(authority);
        let default_port = if scheme == "https" { 443 } else { 80 };

        let (host, port) = if host_port.starts_with('[') {
            // IPv6 literal
            let close = host_port
                .find(']')
                .ok_or_else(|| format!("unterminated IPv6 host in URL: {trimmed}"))?;
            let host = host_port[..=close].to_ascii_lowercase();
            let after = &host_port[close + 1..];
            let port = if let Some(p) = after.strip_prefix(':') {
                p.parse::<u16>()
                    .map_err(|_| format!("invalid port in URL: {trimmed}"))?
            } else if after.is_empty() {
                default_port
            } else {
                return Err(format!("invalid authority in URL: {trimmed}"));
            };
            (host, port)
        } else if let Some((h, p)) = host_port.rsplit_once(':') {
            let port = p
                .parse::<u16>()
                .map_err(|_| format!("invalid port in URL: {trimmed}"))?;
            (h.to_ascii_lowercase(), port)
        } else {
            (host_port.to_ascii_lowercase(), default_port)
        };

        if host.is_empty() || host.chars().any(char::is_whitespace) {
            return Err(format!("invalid host in URL: {trimmed}"));
        }
        if port == 0 {
            return Err(format!("invalid port 0 in URL: {trimmed}"));
        }

        let (raw_path, raw_query) = if let Some((p, q)) = path_and_query.split_once('?') {
            (p, if q.is_empty() { None } else { Some(q) })
        } else {
            (path_and_query, None)
        };

        let path = normalize_path(if raw_path.is_empty() { "/" } else { raw_path });
        let query = raw_query.and_then(canonicalize_query);

        Ok(Self {
            scheme,
            host,
            port,
            path,
            query,
        })
    }

    /// Resolve a potentially relative href against this base URL.
    pub fn resolve(&self, href: &str) -> Option<Self> {
        let h = href.trim();
        if h.is_empty()
            || h.starts_with('#')
            || h.starts_with("mailto:")
            || h.starts_with("javascript:")
            || h.starts_with("tel:")
            || h.starts_with("data:")
        {
            return None;
        }
        if h.starts_with("http://") || h.starts_with("https://") {
            return Self::parse(h).ok();
        }
        if h.starts_with("//") {
            return Self::parse(&format!("{}:{h}", self.scheme)).ok();
        }
        if let Some(after_q) = h.strip_prefix('?') {
            let mut next = self.clone();
            let q = after_q.split('#').next().unwrap_or(after_q);
            next.query = if q.is_empty() {
                None
            } else {
                Some(q.to_string())
            };
            return Some(next);
        }

        let no_frag = h.split('#').next().unwrap_or(h);
        let (rel_path, raw_query) = match no_frag.split_once('?') {
            Some((p, q)) => (p, if q.is_empty() { None } else { Some(q) }),
            None => (no_frag, None),
        };

        let combined_path = if rel_path.starts_with('/') {
            normalize_path(rel_path)
        } else {
            let base_dir = match self.path.rfind('/') {
                Some(idx) => &self.path[..=idx],
                None => "/",
            };
            normalize_path(&format!("{base_dir}{rel_path}"))
        };

        Some(Self {
            scheme: self.scheme.clone(),
            host: self.host.clone(),
            port: self.port,
            path: combined_path,
            query: raw_query.and_then(canonicalize_query),
        })
    }

    /// Origin key (`scheme://host:port`) used for robots.txt and rate limiting.
    pub fn origin(&self) -> String {
        if self.is_default_port() {
            format!("{}://{}", self.scheme, self.host)
        } else {
            format!("{}://{}:{}", self.scheme, self.host, self.port)
        }
    }

    /// `Host` HTTP header value.
    pub fn host_header(&self) -> String {
        if self.is_default_port() {
            self.host.clone()
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    /// Request target (`path` or `path?query`) for HTTP/1.1 GET lines.
    pub fn request_target(&self) -> String {
        match &self.query {
            Some(q) => format!("{}?{q}", self.path),
            None => self.path.clone(),
        }
    }

    /// Canonical string representation suitable for deduplication and display.
    pub fn canonical(&self) -> String {
        format!("{}{}", self.origin(), self.request_target())
    }

    /// Path for robots.txt on this URL's origin.
    pub fn robots_url(&self) -> Self {
        Self {
            scheme: self.scheme.clone(),
            host: self.host.clone(),
            port: self.port,
            path: "/robots.txt".to_string(),
            query: None,
        }
    }

    /// Host authority identifier (`host:port`) for politeness throttling.
    pub fn host_key(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }

    /// Number of path segments, used as a shallow-URL quality signal.
    pub fn path_depth(&self) -> usize {
        self.path.split('/').filter(|seg| !seg.is_empty()).count()
    }

    /// True if port is the scheme's default (80 for HTTP, 443 for HTTPS).
    pub fn is_default_port(&self) -> bool {
        (self.scheme == "http" && self.port == 80) || (self.scheme == "https" && self.port == 443)
    }

    /// Returns true if both URLs share the same host (ignoring trailing dot / case).
    pub fn same_host(&self, other: &Self) -> bool {
        self.host.trim_end_matches('.') == other.host.trim_end_matches('.')
    }
}

impl fmt::Display for ParsedUrl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical())
    }
}

/// Strip common analytics/tracking query parameters and sort remaining pairs canonically.
fn canonicalize_query(raw: &str) -> Option<String> {
    let mut pairs: Vec<&str> = raw
        .split('&')
        .filter(|pair| !pair.is_empty())
        .filter(|pair| {
            let key = pair
                .split_once('=')
                .map(|(k, _)| k)
                .unwrap_or(*pair)
                .to_ascii_lowercase();
            !(key.starts_with("utm_")
                || matches!(
                    key.as_str(),
                    "fbclid" | "gclid" | "msclkid" | "mc_cid" | "mc_eid" | "ref_src"
                ))
        })
        .collect();
    if pairs.is_empty() {
        return None;
    }
    pairs.sort_unstable();
    Some(pairs.join("&"))
}

/// Resolve `.` and `..` segments and collapse duplicate slashes.
fn normalize_path(path: &str) -> String {
    let trailing_slash = path.ends_with('/') && path.len() > 1;
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    if parts.is_empty() {
        return "/".to_string();
    }
    let mut out = String::with_capacity(path.len() + 1);
    for p in parts {
        out.push('/');
        out.push_str(p);
    }
    if trailing_slash {
        out.push('/');
    }
    out
}

/// Decode URL percent-encoding (`%20` and `+` for query strings).
pub fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((h << 4) | l);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Turn URL path segments into searchable words (e.g. `/docs/async-runtime.html` -> `"docs async runtime"`).
pub fn url_searchable_text(url: &str) -> String {
    let Ok(parsed) = ParsedUrl::parse(url) else {
        return url.to_string();
    };
    let mut words = Vec::new();
    for seg in parsed.path.split('/') {
        let trimmed = seg
            .trim_end_matches(".html")
            .trim_end_matches(".htm")
            .trim_end_matches(".php")
            .trim_end_matches(".md");
        if !trimmed.is_empty() {
            words.push(percent_decode(trimmed));
        }
    }
    if let Some(q) = parsed.query {
        words.push(percent_decode(&q));
    }
    words.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_canonicalize() {
        let u = ParsedUrl::parse("HTTP://Example.COM:80/a/b/../c#frag").unwrap();
        assert_eq!(u.canonical(), "http://example.com/a/c");
        assert_eq!(u.port, 80);
        assert_eq!(u.path_depth(), 2);
    }

    #[test]
    fn resolve_relative_links() {
        let base = ParsedUrl::parse("http://127.0.0.1:8080/docs/guide/intro.html").unwrap();
        assert_eq!(
            base.resolve("../api/index.html").unwrap().canonical(),
            "http://127.0.0.1:8080/docs/api/index.html"
        );
        assert_eq!(
            base.resolve("/about").unwrap().canonical(),
            "http://127.0.0.1:8080/about"
        );
        assert!(base.resolve("javascript:void(0)").is_none());
        assert!(base.resolve("#section").is_none());
    }

    #[test]
    fn percent_decode_query() {
        assert_eq!(
            percent_decode("rust+search%20engine%21"),
            "rust search engine!"
        );
    }

    #[test]
    fn strips_tracking_params_and_rejects_port_zero() {
        let u = ParsedUrl::parse("http://example.com/post?b=2&utm_source=x&fbclid=y&a=1").unwrap();
        assert_eq!(u.canonical(), "http://example.com/post?a=1&b=2");
        assert!(ParsedUrl::parse("http://example.com:0/").is_err());
        assert!(ParsedUrl::parse("http://example.com/\nfoo").is_err());
    }
}
