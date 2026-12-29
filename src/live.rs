//! Zero-API-key live keyword web search & auto-indexing bridge.
//!
//! When Cairn's local learned index has sparse matches (e.g. fresh install or brand-new
//! keywords), Cairn fetches live results from public web sources in parallel/fallback order:
//!   1. DuckDuckGo HTML (`https://html.duckduckgo.com/html/?q=...`)
//!   2. DuckDuckGo Lite (`https://lite.duckduckgo.com/lite/?q=...`)
//!   3. Mojeek HTML (`https://www.mojeek.com/search?q=...`)
//!   4. DuckDuckGo Instant Answer JSON (`https://api.duckduckgo.com/?q=...&format=json`)
//!   5. Wikipedia Search / OpenSearch API (`https://en.wikipedia.org/w/api.php`)
//!
//! Every returned URL is safety-checked via `inspect_url_safety`, deduplicated, and
//! ingested into Cairn's local BM25F + PageRank index so future searches work offline
//! and improve continuously from clicks, dwell time, and ratings.

use std::collections::HashSet;
use std::time::Duration;

use crate::html::decode_entities;
use crate::http_client::{fetch, HttpConfig};
use crate::json::Json;
use crate::safety::inspect_url_safety;
use crate::url::{percent_decode, ParsedUrl};

/// Single live web search result ready for display and automatic local indexing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveSearchResult {
    pub url: String,
    pub title: String,
    pub snippet: String,
    pub source: &'static str,
}

/// Query public web search sources until up to `limit` clean keyword results are collected.
pub fn live_keyword_search(query: &str, limit: usize) -> Vec<LiveSearchResult> {
    let trimmed = query.trim();
    if trimmed.is_empty() || limit == 0 {
        return Vec::new();
    }
    let encoded = percent_encode_component(trimmed);
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<LiveSearchResult> = Vec::new();

    let web_cfg = HttpConfig {
        user_agent: "Mozilla/5.0".to_string(),
        timeout: Duration::from_secs(6),
        max_body_bytes: 1_500_000,
        max_redirects: 4,
        enable_openssl_tls: true,
        block_private_ips: false,
    };

    // 1. DuckDuckGo HTML
    if let Ok(resp) = fetch_url(&format!("https://html.duckduckgo.com/html/?q={encoded}"), &web_cfg)
        && resp.status == 200
    {
        push_unique(&mut out, &mut seen, parse_ddg_html(&resp.text_lossy()), limit);
    }

    // 2. DuckDuckGo Lite fallback
    if out.len() < 4
        && let Ok(resp) = fetch_url(&format!("https://lite.duckduckgo.com/lite/?q={encoded}"), &web_cfg)
        && resp.status == 200
    {
        push_unique(&mut out, &mut seen, parse_ddg_lite(&resp.text_lossy()), limit);
    }

    // 3. Mojeek HTML fallback
    if out.len() < 4
        && let Ok(resp) = fetch_url(&format!("https://www.mojeek.com/search?q={encoded}"), &web_cfg)
        && resp.status == 200
    {
        push_unique(&mut out, &mut seen, parse_mojeek_html(&resp.text_lossy()), limit);
    }

    // 4. DuckDuckGo Instant Answer JSON (great for topics/definitions/entities)
    if out.len() < limit
        && let Ok(resp) = fetch_url(
            &format!("https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1&skip_disambig=1"),
            &web_cfg,
        )
        && resp.status == 200
    {
        push_unique(&mut out, &mut seen, parse_ddg_instant_json(&resp.text_lossy()), limit);
    }

    // 5. Wikipedia API (requires descriptive User-Agent per Wikimedia policy)
    if out.len() < limit {
        let wiki_cfg = HttpConfig {
            user_agent: "CairnSearch/0.3 (+https://github.com/kunalbuddhewar0235-sudo/cairn-search)"
                .to_string(),
            ..web_cfg
        };
        if let Ok(resp) = fetch_url(
            &format!(
                "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={encoded}&format=json&srlimit={}",
                limit.min(8)
            ),
            &wiki_cfg,
        ) && resp.status == 200
        {
            push_unique(&mut out, &mut seen, parse_wiki_query_json(&resp.text_lossy()), limit);
        }
        if out.len() < 3
            && let Ok(resp) = fetch_url(
                &format!(
                    "https://en.wikipedia.org/w/api.php?action=opensearch&search={encoded}&limit={}&format=json",
                    limit.min(6)
                ),
                &wiki_cfg,
            )
            && resp.status == 200
        {
            push_unique(&mut out, &mut seen, parse_wiki_opensearch_json(&resp.text_lossy()), limit);
        }
    }

    out.truncate(limit);
    out
}

fn fetch_url(raw: &str, cfg: &HttpConfig) -> Result<crate::http_client::HttpResponse, String> {
    let parsed = ParsedUrl::parse(raw)?;
    fetch(&parsed, cfg)
}

fn push_unique(
    dst: &mut Vec<LiveSearchResult>,
    seen: &mut HashSet<String>,
    items: Vec<LiveSearchResult>,
    limit: usize,
) {
    for item in items {
        if dst.len() >= limit {
            break;
        }
        if !inspect_url_safety(&item.url).safe_to_open {
            continue;
        }
        let Ok(parsed) = ParsedUrl::parse(&item.url) else {
            continue;
        };
        let canon = parsed.canonical();
        if item.title.trim().is_empty() || !seen.insert(canon.clone()) {
            continue;
        }
        dst.push(LiveSearchResult {
            url: canon,
            title: item.title.trim().to_string(),
            snippet: item.snippet.trim().to_string(),
            source: item.source,
        });
    }
}

/// Parse DuckDuckGo HTML endpoint (`result__a` + `result__snippet`).
pub fn parse_ddg_html(html: &str) -> Vec<LiveSearchResult> {
    let mut results = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = html[cursor..].find("result__a") {
        let marker = cursor + rel;
        let tag_start = html[..marker].rfind('<').unwrap_or(marker);
        let Some(open_end_rel) = html[marker..].find('>') else {
            break;
        };
        let open_tag = &html[tag_start..marker + open_end_rel + 1];
        let after_open = marker + open_end_rel + 1;
        let Some(close_rel) = html[after_open..].find("</a>") else {
            break;
        };
        let raw_title = &html[after_open..after_open + close_rel];
        cursor = after_open + close_rel + 4;

        let Some(href) = extract_attr(open_tag, "href") else {
            continue;
        };
        let Some(url) = unwrap_ddg_redirect(&href) else {
            continue;
        };
        let title = clean_html_text(raw_title);

        let window_end = (cursor + 1200).min(html.len());
        let window = &html[cursor..window_end];
        let snippet = window
            .find("result__snippet")
            .and_then(|sidx| {
                let s_open = window[sidx..].find('>')? + sidx + 1;
                let s_end = window[s_open..]
                    .find("</a>")
                    .or_else(|| window[s_open..].find("</div>"))?
                    + s_open;
                Some(clean_html_text(&window[s_open..s_end]))
            })
            .unwrap_or_default();

        if !title.is_empty() {
            results.push(LiveSearchResult {
                url,
                title,
                snippet,
                source: "ddg",
            });
        }
    }
    results
}

/// Parse DuckDuckGo Lite endpoint (`result-link` + `result-snippet`).
pub fn parse_ddg_lite(html: &str) -> Vec<LiveSearchResult> {
    let mut results = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = html[cursor..].find("result-link") {
        let marker = cursor + rel;
        let tag_start = html[..marker].rfind('<').unwrap_or(marker);
        let Some(open_end_rel) = html[marker..].find('>') else {
            break;
        };
        let open_tag = &html[tag_start..marker + open_end_rel + 1];
        let after_open = marker + open_end_rel + 1;
        let Some(close_rel) = html[after_open..].find("</a>") else {
            break;
        };
        let title = clean_html_text(&html[after_open..after_open + close_rel]);
        cursor = after_open + close_rel + 4;

        let Some(href) = extract_attr(open_tag, "href") else {
            continue;
        };
        let Some(url) = unwrap_ddg_redirect(&href) else {
            continue;
        };
        let window_end = (cursor + 1200).min(html.len());
        let window = &html[cursor..window_end];
        let snippet = window
            .find("result-snippet")
            .and_then(|sidx| {
                let s_open = window[sidx..].find('>')? + sidx + 1;
                let s_end = window[s_open..].find("</td>")? + s_open;
                Some(clean_html_text(&window[s_open..s_end]))
            })
            .unwrap_or_default();

        if !title.is_empty() {
            results.push(LiveSearchResult {
                url,
                title,
                snippet,
                source: "ddg-lite",
            });
        }
    }
    results
}

/// Parse Mojeek search results (`class="ob"` link + `class="s"` snippet).
pub fn parse_mojeek_html(html: &str) -> Vec<LiveSearchResult> {
    let mut results = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = html[cursor..].find("class=\"ob\"") {
        let marker = cursor + rel;
        let tag_start = html[..marker].rfind('<').unwrap_or(marker);
        let Some(open_end_rel) = html[marker..].find('>') else {
            break;
        };
        let open_tag = &html[tag_start..marker + open_end_rel + 1];
        let after_open = marker + open_end_rel + 1;
        let Some(close_rel) = html[after_open..].find("</a>") else {
            break;
        };
        let title = clean_html_text(&html[after_open..after_open + close_rel]);
        cursor = after_open + close_rel + 4;

        let Some(href) = extract_attr(open_tag, "href") else {
            continue;
        };
        if !href.starts_with("http://") && !href.starts_with("https://") {
            continue;
        }
        let window_end = (cursor + 1200).min(html.len());
        let window = &html[cursor..window_end];
        let snippet = window
            .find("class=\"s\"")
            .and_then(|sidx| {
                let s_open = window[sidx..].find('>')? + sidx + 1;
                let s_end = window[s_open..].find("</p>")? + s_open;
                Some(clean_html_text(&window[s_open..s_end]))
            })
            .unwrap_or_default();

        if !title.is_empty() {
            results.push(LiveSearchResult {
                url: decode_entities(&href),
                title,
                snippet,
                source: "mojeek",
            });
        }
    }
    results
}

/// Parse DuckDuckGo Instant Answer JSON response.
pub fn parse_ddg_instant_json(raw: &str) -> Vec<LiveSearchResult> {
    let Ok(json) = Json::parse(raw) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let abs_text = json.get("AbstractText").and_then(Json::as_str).unwrap_or("").trim();
    let abs_url = json.get("AbstractURL").and_then(Json::as_str).unwrap_or("").trim();
    let heading = json.get("Heading").and_then(Json::as_str).unwrap_or("").trim();
    if !abs_text.is_empty() && !abs_url.is_empty() {
        out.push(LiveSearchResult {
            url: abs_url.to_string(),
            title: if heading.is_empty() {
                "Summary".to_string()
            } else {
                heading.to_string()
            },
            snippet: abs_text.to_string(),
            source: "ddg-instant",
        });
    }
    if let Some(topics) = json.get("RelatedTopics").and_then(Json::as_array) {
        for topic in topics {
            if let (Some(u), Some(t)) = (
                topic.get("FirstURL").and_then(Json::as_str),
                topic.get("Text").and_then(Json::as_str),
            ) {
                let title = t.split(" - ").next().unwrap_or(t).trim().to_string();
                out.push(LiveSearchResult {
                    url: u.to_string(),
                    title,
                    snippet: t.trim().to_string(),
                    source: "ddg-instant",
                });
            }
        }
    }
    out
}

/// Parse Wikipedia `action=query&list=search` JSON.
pub fn parse_wiki_query_json(raw: &str) -> Vec<LiveSearchResult> {
    let Ok(json) = Json::parse(raw) else {
        return Vec::new();
    };
    let Some(items) = json
        .get("query")
        .and_then(|q| q.get("search"))
        .and_then(Json::as_array)
    else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| {
            let title = item.get("title").and_then(Json::as_str)?.trim();
            let raw_snip = item.get("snippet").and_then(Json::as_str).unwrap_or("");
            let slug = title.replace(' ', "_");
            Some(LiveSearchResult {
                url: format!("https://en.wikipedia.org/wiki/{}", percent_encode_component(&slug)),
                title: title.to_string(),
                snippet: clean_html_text(raw_snip),
                source: "wikipedia",
            })
        })
        .collect()
}

/// Parse Wikipedia `action=opensearch` JSON array `[query, titles, descs, urls]`.
pub fn parse_wiki_opensearch_json(raw: &str) -> Vec<LiveSearchResult> {
    let Ok(json) = Json::parse(raw) else {
        return Vec::new();
    };
    let Some(arr) = json.as_array() else {
        return Vec::new();
    };
    let (Some(titles), Some(descs), Some(urls)) = (
        arr.get(1).and_then(Json::as_array),
        arr.get(2).and_then(Json::as_array),
        arr.get(3).and_then(Json::as_array),
    ) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for i in 0..titles.len().min(urls.len()) {
        let Some(title) = titles[i].as_str() else { continue };
        let Some(url) = urls[i].as_str() else { continue };
        let desc = descs.get(i).and_then(Json::as_str).unwrap_or("").trim();
        out.push(LiveSearchResult {
            url: url.to_string(),
            title: title.to_string(),
            snippet: if desc.is_empty() {
                format!("Wikipedia article about {title}.")
            } else {
                desc.to_string()
            },
            source: "wikipedia",
        });
    }
    out
}

fn unwrap_ddg_redirect(raw_href: &str) -> Option<String> {
    let href = decode_entities(raw_href.trim());
    if href.starts_with("http://") || href.starts_with("https://") {
        if let Some((_, q)) = href.split_once('?')
            && href.contains("duckduckgo.com/l/")
        {
            return extract_uddg_param(q);
        }
        return Some(href);
    }
    if href.starts_with("//duckduckgo.com/l/")
        && let Some((_, q)) = href.split_once('?')
    {
        return extract_uddg_param(q);
    }
    None
}

fn extract_uddg_param(query: &str) -> Option<String> {
    for part in query.split('&') {
        if let Some(val) = part.strip_prefix("uddg=") {
            let decoded = percent_decode(val);
            if decoded.starts_with("http://") || decoded.starts_with("https://") {
                return Some(decoded);
            }
        }
    }
    None
}

fn extract_attr(tag: &str, name: &str) -> Option<String> {
    let needle = format!("{name}=\"");
    if let Some(idx) = tag.find(&needle) {
        let start = idx + needle.len();
        let end = tag[start..].find('"')? + start;
        return Some(tag[start..end].to_string());
    }
    let needle_sq = format!("{name}='");
    if let Some(idx) = tag.find(&needle_sq) {
        let start = idx + needle_sq.len();
        let end = tag[start..].find('\'')? + start;
        return Some(tag[start..end].to_string());
    }
    None
}

fn clean_html_text(raw: &str) -> String {
    let mut no_tags = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                no_tags.push(' ');
            }
            _ if !in_tag => no_tags.push(ch),
            _ => {}
        }
    }
    let decoded = decode_entities(&no_tags);
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn percent_encode_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for b in input.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ddg_html_redirect_and_snippet() {
        let sample = r#"
        <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Frust%2Dlang.org%2F&amp;rut=abc">Rust <b>Language</b></a>
        <a class="result__snippet">A language empowering <b>everyone</b> to build reliable software.</a>
        "#;
        let items = parse_ddg_html(sample);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].url, "https://rust-lang.org/");
        assert_eq!(items[0].title, "Rust Language");
        assert!(items[0].snippet.contains("reliable software"));
    }

    #[test]
    fn parses_wiki_opensearch_json() {
        let sample = r#"["rust",["Rust (programming language)"],["Systems language"],["https://en.wikipedia.org/wiki/Rust_(programming_language)"]]"#;
        let items = parse_wiki_opensearch_json(sample);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].title, "Rust (programming language)");
        assert_eq!(items[0].snippet, "Systems language");
    }
}
