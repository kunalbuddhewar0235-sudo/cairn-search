//! Pure-Rust XML Sitemap and Sitemap Index parser (`<urlset>` and `<sitemapindex>`).

use crate::html::decode_entities;
use crate::http_client::{HttpConfig, fetch};
use crate::url::ParsedUrl;

const MAX_SITEMAP_URLS: usize = 2_000;
const MAX_NESTED_SITEMAPS: usize = 5;

/// Single URL discovered in an XML sitemap with optional crawl priority.
#[derive(Debug, Clone, PartialEq)]
pub struct SitemapEntry {
    pub url: String,
    pub priority: f64,
}

/// Parsed content of an XML sitemap file.
#[derive(Debug, Clone, Default)]
pub struct ParsedSitemap {
    pub urls: Vec<SitemapEntry>,
    pub nested_sitemaps: Vec<String>,
}

/// Parse raw XML sitemap or sitemap-index content safely with zero external crates.
pub fn parse_sitemap_xml(xml: &str) -> ParsedSitemap {
    let mut out = ParsedSitemap::default();
    let lower = xml.to_ascii_lowercase();

    // Parse `<sitemap>...</sitemap>` index references.
    let mut pos = 0usize;
    while let Some(rel_start) = lower[pos..].find("<sitemap") {
        let abs_start = pos + rel_start;
        // Skip `<sitemapindex`.
        let after_tag = lower[abs_start + 8..].chars().next().unwrap_or(' ');
        if after_tag.is_ascii_alphanumeric() {
            pos = abs_start + 8;
            continue;
        }
        let Some(rel_end) = lower[abs_start..].find("</sitemap>") else {
            break;
        };
        let block = &xml[abs_start..abs_start + rel_end];
        if let Some(loc) = extract_tag_value(block, "loc") {
            let clean = decode_entities(loc.trim());
            if !clean.is_empty() && out.nested_sitemaps.len() < MAX_NESTED_SITEMAPS {
                out.nested_sitemaps.push(clean);
            }
        }
        pos = abs_start + rel_end + 10;
    }

    // Parse `<url>...</url>` entries.
    pos = 0;
    while out.urls.len() < MAX_SITEMAP_URLS {
        let Some(rel_start) = lower[pos..].find("<url") else {
            break;
        };
        let abs_start = pos + rel_start;
        let after_tag = lower[abs_start + 4..].chars().next().unwrap_or(' ');
        if after_tag.is_ascii_alphanumeric() {
            pos = abs_start + 4;
            continue;
        }
        let Some(rel_end) = lower[abs_start..].find("</url>") else {
            break;
        };
        let block = &xml[abs_start..abs_start + rel_end];
        if let Some(loc) = extract_tag_value(block, "loc") {
            let clean = decode_entities(loc.trim());
            if !clean.is_empty() {
                let priority = extract_tag_value(block, "priority")
                    .and_then(|p| p.trim().parse::<f64>().ok())
                    .filter(|p| p.is_finite())
                    .map(|p| p.clamp(0.0, 1.0))
                    .unwrap_or(0.5);
                out.urls.push(SitemapEntry {
                    url: clean,
                    priority,
                });
            }
        }
        pos = abs_start + rel_end + 6;
    }

    out
}

/// Fetch a sitemap URL (and up to 1 level of nested `<sitemapindex>` entries) safely.
pub fn fetch_sitemap_urls(
    sitemap_url: &str,
    http_cfg: &HttpConfig,
    max_urls: usize,
) -> Vec<SitemapEntry> {
    let mut collected = Vec::new();
    let mut cfg = http_cfg.clone();
    cfg.max_body_bytes = cfg.max_body_bytes.min(4 * 1024 * 1024);

    let Ok(parsed_root) = ParsedUrl::parse(sitemap_url) else {
        return collected;
    };
    let Ok(resp) = fetch(&parsed_root, &cfg) else {
        return collected;
    };
    if !(200..300).contains(&resp.status) {
        return collected;
    }

    let first = parse_sitemap_xml(&resp.text_lossy());
    collected.extend(first.urls);

    for nested in first.nested_sitemaps.into_iter().take(MAX_NESTED_SITEMAPS) {
        if collected.len() >= max_urls {
            break;
        }
        if let Ok(nested_url) = ParsedUrl::parse(&nested)
            && nested_url.same_host(&parsed_root)
            && let Ok(nresp) = fetch(&nested_url, &cfg)
            && (200..300).contains(&nresp.status)
        {
            let sub = parse_sitemap_xml(&nresp.text_lossy());
            collected.extend(sub.urls);
        }
    }

    collected.truncate(max_urls);
    collected
}

fn extract_tag_value<'a>(block: &'a str, tag: &str) -> Option<&'a str> {
    let lower = block.to_ascii_lowercase();
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let start_idx = lower.find(&open)?;
    let gt_off = lower[start_idx..].find('>')?;
    let val_start = start_idx + gt_off + 1;
    let end_off = lower[val_start..].find(&close)?;
    Some(&block[val_start..val_start + end_off])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_urlset_and_sitemap_index() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
        <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
          <url><loc>https://example.com/a?x=1&amp;y=2</loc><priority>0.9</priority></url>
          <url><loc>https://example.com/b</loc></url>
        </urlset>"#;
        let parsed = parse_sitemap_xml(xml);
        assert_eq!(parsed.urls.len(), 2);
        assert_eq!(parsed.urls[0].url, "https://example.com/a?x=1&y=2");
        assert!((parsed.urls[0].priority - 0.9).abs() < 0.001);

        let idx = r#"<sitemapindex><sitemap><loc>https://example.com/s1.xml</loc></sitemap></sitemapindex>"#;
        let parsed_idx = parse_sitemap_xml(idx);
        assert_eq!(
            parsed_idx.nested_sitemaps,
            vec!["https://example.com/s1.xml"]
        );
    }
}
