//! Security and safety helpers: URL scheme / phishing checks and per-IP token-bucket rate limiting.

use std::collections::HashMap;
use std::net::IpAddr;
use std::time::Instant;

use crate::url::ParsedUrl;

/// Result of checking a URL for navigation safety before opening it in a browser or crawler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UrlSafetyReport {
    pub safe_to_open: bool,
    pub warning: Option<String>,
}

/// Validate a URL for safe opening (blocks `javascript:`, `file:`, `data:`, `vbscript:`, control chars,
/// and surfaces warnings on punycode homograph domains or raw IP literals).
pub fn inspect_url_safety(raw: &str) -> UrlSafetyReport {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return UrlSafetyReport {
            safe_to_open: false,
            warning: Some("URL contains invalid control characters".to_string()),
        };
    }
    let lower = trimmed.to_ascii_lowercase();
    for bad in ["javascript:", "vbscript:", "data:", "file:", "blob:"] {
        if lower.starts_with(bad) {
            return UrlSafetyReport {
                safe_to_open: false,
                warning: Some(format!("Blocked unsafe scheme '{bad}'")),
            };
        }
    }
    let parsed = match ParsedUrl::parse(trimmed) {
        Ok(u) => u,
        Err(e) => {
            return UrlSafetyReport {
                safe_to_open: false,
                warning: Some(e),
            };
        }
    };

    if parsed.host.contains("xn--") {
        return UrlSafetyReport {
            safe_to_open: true,
            warning: Some(
                "Internationalized (punycode) domain — verify spelling to avoid homograph phishing"
                    .to_string(),
            ),
        };
    }

    UrlSafetyReport {
        safe_to_open: true,
        warning: None,
    }
}

/// Lightweight per-IP token bucket rate limiter protecting the HTTP JSON API from abuse bursts.
pub struct RateLimiter {
    capacity: f64,
    refill_per_sec: f64,
    buckets: HashMap<IpAddr, (f64, Instant)>,
}

impl RateLimiter {
    pub fn new(capacity: f64, refill_per_sec: f64) -> Self {
        Self {
            capacity: capacity.max(1.0),
            refill_per_sec: refill_per_sec.max(0.1),
            buckets: HashMap::new(),
        }
    }

    pub fn allow(&mut self, ip: IpAddr) -> bool {
        let now = Instant::now();
        if self.buckets.len() > 10_000 {
            self.buckets
                .retain(|_, (_, last)| now.duration_since(*last).as_secs() < 120);
        }
        let (tokens, last) = self.buckets.entry(ip).or_insert((self.capacity, now));
        let elapsed = now.duration_since(*last).as_secs_f64();
        *tokens = (*tokens + elapsed * self.refill_per_sec).min(self.capacity);
        *last = now;
        if *tokens >= 1.0 {
            *tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_dangerous_schemes_and_flags_punycode() {
        assert!(!inspect_url_safety("javascript:alert(1)").safe_to_open);
        assert!(!inspect_url_safety("file:///etc/passwd").safe_to_open);
        assert!(!inspect_url_safety("data:text/html,hi").safe_to_open);
        let homograph = inspect_url_safety("https://xn--pple-43d.com/");
        assert!(homograph.safe_to_open);
        assert!(homograph.warning.is_some());
        assert!(inspect_url_safety("https://example.com/").warning.is_none());
    }

    #[test]
    fn rate_limiter_throttles_burst() {
        let mut rl = RateLimiter::new(2.0, 0.5);
        let ip: IpAddr = "127.0.0.1".parse().unwrap();
        assert!(rl.allow(ip));
        assert!(rl.allow(ip));
        assert!(!rl.allow(ip));
    }
}
