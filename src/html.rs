//! Pure-Rust HTML extractor, entity decoder, and query-aware snippet builder.

use crate::text::unique_stems;
use crate::url::ParsedUrl;

/// Outgoing hyperlink discovered on a crawled page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedLink {
    pub url: String,
    pub anchor_text: String,
    pub nofollow: bool,
}

/// Structured content extracted from an HTML document.
#[derive(Debug, Clone, Default)]
pub struct ExtractedPage {
    pub title: String,
    pub description: String,
    pub headings: String,
    pub body: String,
    pub links: Vec<ExtractedLink>,
    pub canonical_url: Option<String>,
    pub noindex: bool,
    pub nofollow: bool,
}

/// Parse raw HTML into structured searchable fields and resolved links.
pub fn extract_html(html: &str, base_url: Option<&ParsedUrl>) -> ExtractedPage {
    let mut page = ExtractedPage::default();
    let mut effective_base = base_url.cloned();
    let bytes = html.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    let mut in_title = false;
    let mut in_heading = false;
    let mut in_anchor: Option<(String, bool, String)> = None;
    let mut title_buf = String::new();
    let mut heading_buf = String::new();
    let mut body_buf = String::new();

    while i < len {
        if bytes[i] == b'<' {
            // HTML comment <!-- ... -->
            if html[i..].starts_with("<!--") {
                if let Some(end) = html[i + 4..].find("-->") {
                    i += 4 + end + 3;
                    continue;
                }
                break;
            }
            // DOCTYPE / processing instructions
            if html[i..].starts_with("<!") || html[i..].starts_with("<?") {
                if let Some(end) = find_tag_end(html, i + 2) {
                    i = end + 1;
                    continue;
                }
                break;
            }

            let Some(tag_end) = find_tag_end(html, i + 1) else {
                break;
            };
            let raw_tag = html[i + 1..tag_end].trim();
            i = tag_end + 1;

            if raw_tag.is_empty() {
                continue;
            }

            let is_closing = raw_tag.starts_with('/');
            let tag_body = raw_tag.strip_prefix('/').unwrap_or(raw_tag).trim();
            let name_end = tag_body
                .find(|c: char| c.is_ascii_whitespace() || c == '/')
                .unwrap_or(tag_body.len());
            let tag_name = tag_body[..name_end].to_ascii_lowercase();
            let attrs_str = &tag_body[name_end..];

            if !is_closing {
                // Skip raw text blocks entirely (<script>, <style>, <noscript>, <svg>, <template>)
                if matches!(
                    tag_name.as_str(),
                    "script" | "style" | "noscript" | "svg" | "template"
                ) {
                    let close_pat = format!("</{tag_name}");
                    if !raw_tag.ends_with('/') {
                        i = skip_until_closing_tag(html, i, &close_pat);
                    }
                    continue;
                }

                match tag_name.as_str() {
                    "title" => in_title = true,
                    "base" => {
                        let attrs = parse_attributes(attrs_str);
                        if let Some(href) = attr_value(&attrs, "href") {
                            let decoded = decode_entities(href);
                            let resolved = match base_url {
                                Some(b) => b.resolve(&decoded),
                                None => ParsedUrl::parse(&decoded).ok(),
                            };
                            if let Some(u) = resolved {
                                effective_base = Some(u);
                            }
                        }
                    }
                    "link" => {
                        let attrs = parse_attributes(attrs_str);
                        let rel = attr_value(&attrs, "rel")
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        if rel.split_whitespace().any(|r| r == "canonical")
                            && let Some(href) = attr_value(&attrs, "href")
                        {
                            let decoded = decode_entities(href);
                            let resolved = match effective_base.as_ref() {
                                Some(b) => b.resolve(&decoded),
                                None => ParsedUrl::parse(&decoded).ok(),
                            };
                            if let Some(canon) = resolved {
                                let same_origin_ok = base_url
                                    .is_none_or(|b| b.same_host(&canon));
                                if same_origin_ok && page.canonical_url.is_none() {
                                    page.canonical_url = Some(canon.canonical());
                                }
                            }
                        }
                    }
                    "h1" | "h2" | "h3" => {
                        in_heading = true;
                        push_space(&mut body_buf);
                        push_space(&mut heading_buf);
                    }
                    "meta" => {
                        let attrs = parse_attributes(attrs_str);
                        let name = attr_value(&attrs, "name")
                            .or_else(|| attr_value(&attrs, "property"))
                            .map(|s| s.to_ascii_lowercase());
                        let content = attr_value(&attrs, "content").unwrap_or("");
                        match name.as_deref() {
                            Some("description") | Some("og:description") => {
                                if page.description.is_empty() && !content.trim().is_empty() {
                                    page.description =
                                        collapse_whitespace(&decode_entities(content));
                                }
                            }
                            Some("robots") => {
                                let lower = content.to_ascii_lowercase();
                                if lower.contains("noindex") {
                                    page.noindex = true;
                                }
                                if lower.contains("nofollow") {
                                    page.nofollow = true;
                                }
                            }
                            _ => {}
                        }
                    }
                    "a" => {
                        let attrs = parse_attributes(attrs_str);
                        if let Some(href) = attr_value(&attrs, "href") {
                            let decoded_href = decode_entities(href);
                            let rel = attr_value(&attrs, "rel")
                                .unwrap_or("")
                                .to_ascii_lowercase();
                            let nofollow = rel.split_whitespace().any(|r| r == "nofollow");
                            let resolved = match effective_base.as_ref() {
                                Some(base) => base.resolve(&decoded_href).map(|u| u.canonical()),
                                None => ParsedUrl::parse(&decoded_href).ok().map(|u| u.canonical()),
                            };
                            if let Some(url) = resolved {
                                in_anchor = Some((url, nofollow, String::new()));
                            }
                        }
                    }
                    "p" | "div" | "br" | "li" | "tr" | "td" | "th" | "section" | "article"
                    | "header" | "footer" | "main" | "nav" | "pre" | "blockquote" | "h4" | "h5"
                    | "h6" => {
                        push_space(&mut body_buf);
                    }
                    _ => {}
                }
            } else {
                match tag_name.as_str() {
                    "title" => in_title = false,
                    "h1" | "h2" | "h3" => {
                        in_heading = false;
                        push_space(&mut heading_buf);
                        push_space(&mut body_buf);
                    }
                    "a" => {
                        if let Some((url, nofollow, anchor_raw)) = in_anchor.take() {
                            let anchor_text = collapse_whitespace(&anchor_raw);
                            page.links.push(ExtractedLink {
                                url,
                                anchor_text,
                                nofollow,
                            });
                        }
                    }
                    "p" | "div" | "li" | "tr" | "section" | "article" | "blockquote" => {
                        push_space(&mut body_buf);
                    }
                    _ => {}
                }
            }
        } else {
            let next_lt = html[i..].find('<').map(|off| i + off).unwrap_or(len);
            let text_chunk = decode_entities(&html[i..next_lt]);
            i = next_lt;

            if in_title {
                title_buf.push_str(&text_chunk);
            } else {
                if in_heading {
                    heading_buf.push_str(&text_chunk);
                }
                body_buf.push_str(&text_chunk);
                if let Some((_, _, ref mut anchor_raw)) = in_anchor {
                    anchor_raw.push_str(&text_chunk);
                }
            }
        }
    }

    // Flush unclosed trailing anchor gracefully
    if let Some((url, nofollow, anchor_raw)) = in_anchor.take() {
        page.links.push(ExtractedLink {
            url,
            anchor_text: collapse_whitespace(&anchor_raw),
            nofollow,
        });
    }

    page.title = collapse_whitespace(&title_buf);
    page.headings = collapse_whitespace(&heading_buf);
    page.body = collapse_whitespace(&body_buf);
    if page.description.is_empty() {
        page.description = truncate_chars(&page.body, 200);
    }
    page
}

/// Extract a concise snippet centered around the densest cluster of query terms.
pub fn build_snippet(body: &str, description: &str, query: &str, max_chars: usize) -> String {
    let source = if body.trim().is_empty() {
        description
    } else {
        body
    };
    let chars: Vec<char> = source.chars().collect();
    if chars.len() <= max_chars {
        return source.trim().to_string();
    }

    let q_stems = unique_stems(query);
    if q_stems.is_empty() {
        return format!("{}...", truncate_chars(source, max_chars));
    }

    let lower_source = source.to_lowercase();
    let mut best_pos = 0usize;
    let mut best_hits = 0usize;

    // Sample candidate word positions where query stems/prefixes appear
    let step = (chars.len() / 24).max(16);
    let mut char_idx = 0usize;
    while char_idx < chars.len() {
        let end_idx = (char_idx + max_chars).min(chars.len());
        let byte_start = char_to_byte(source, char_idx);
        let byte_end = char_to_byte(source, end_idx);
        let window = &lower_source[byte_start.min(lower_source.len())..byte_end.min(lower_source.len())];
        let hits = q_stems
            .iter()
            .filter(|stem| window.contains(stem.as_str()))
            .count();
        if hits > best_hits {
            best_hits = hits;
            best_pos = char_idx;
        }
        char_idx += step;
    }

    if best_hits == 0 && !description.trim().is_empty() {
        return truncate_chars(description, max_chars);
    }

    // Snap window start forward to a word boundary when mid-document
    let mut start = best_pos;
    if start > 0 {
        while start < chars.len() && !chars[start].is_whitespace() && start - best_pos < 24 {
            start += 1;
        }
        while start < chars.len() && chars[start].is_whitespace() {
            start += 1;
        }
    }
    let mut end = (start + max_chars).min(chars.len());
    if end < chars.len() {
        while end > start && !chars[end - 1].is_whitespace() && end + 20 > start + max_chars {
            end -= 1;
        }
    }

    let mut out = String::new();
    if start > 0 {
        out.push_str("...");
    }
    let slice: String = chars[start..end].iter().collect();
    out.push_str(slice.trim());
    if end < chars.len() {
        out.push_str("...");
    }
    out
}

fn char_to_byte(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map(|(b, _)| b)
        .unwrap_or(s.len())
}

fn find_tag_end(html: &str, start: usize) -> Option<usize> {
    let bytes = html.as_bytes();
    let mut quote: Option<u8> = None;
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(q) if b == q => quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => quote = Some(b),
            None if b == b'>' => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

fn skip_until_closing_tag(html: &str, start: usize, close_pat_lower: &str) -> usize {
    let bytes = html.as_bytes();
    let pat = close_pat_lower.as_bytes();
    let mut i = start;
    while i + pat.len() <= bytes.len() {
        if bytes[i] == b'<'
            && bytes[i..i + pat.len()].eq_ignore_ascii_case(pat)
        {
            if let Some(end) = find_tag_end(html, i + pat.len()) {
                return end + 1;
            }
            return bytes.len();
        }
        i += 1;
    }
    bytes.len()
}

fn parse_attributes(input: &str) -> Vec<(String, String)> {
    let mut attrs = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let name_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'/'
        {
            i += 1;
        }
        let name = input[name_start..i].to_ascii_lowercase();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let val = if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let q = bytes[i];
                i += 1;
                let vs = i;
                while i < bytes.len() && bytes[i] != q {
                    i += 1;
                }
                let v = input[vs..i].to_string();
                if i < bytes.len() {
                    i += 1;
                }
                v
            } else {
                let vs = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' {
                    i += 1;
                }
                input[vs..i].to_string()
            };
            if !name.is_empty() {
                attrs.push((name, val));
            }
        } else if !name.is_empty() {
            attrs.push((name, String::new()));
        }
    }
    attrs
}

fn attr_value<'a>(attrs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

/// Decode common named and numeric HTML character entities.
pub fn decode_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';').filter(|&idx| idx <= 10) {
            let entity = &after[..semi];
            if let Some(decoded) = resolve_entity(entity) {
                out.push_str(&decoded);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn resolve_entity(entity: &str) -> Option<String> {
    if let Some(hex) = entity
        .strip_prefix("#x")
        .or_else(|| entity.strip_prefix("#X"))
    {
        let code = u32::from_str_radix(hex, 16).ok()?;
        return char::from_u32(code).map(|c| c.to_string());
    }
    if let Some(dec) = entity.strip_prefix('#') {
        let code = dec.parse::<u32>().ok()?;
        return char::from_u32(code).map(|c| c.to_string());
    }
    let s = match entity {
        "amp" => "&",
        "lt" => "<",
        "gt" => ">",
        "quot" => "\"",
        "apos" => "'",
        "nbsp" => " ",
        "mdash" => "—",
        "ndash" => "–",
        "hellip" => "…",
        "copy" => "©",
        "rsquo" | "lsquo" => "'",
        "rdquo" | "ldquo" => "\"",
        _ => return None,
    };
    Some(s.to_string())
}

fn push_space(buf: &mut String) {
    if !buf.ends_with(' ') && !buf.is_empty() {
        buf.push(' ');
    }
}

pub fn collapse_whitespace(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_ws = true;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn truncate_chars(input: &str, max_chars: usize) -> String {
    input.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_fields_and_strip_scripts() {
        let html = r#"
            <html>
              <head>
                <title>Rust &amp; Search</title>
                <meta name="description" content="Adaptive pure Rust search engine.">
                <style>body { color: red; }</style>
              </head>
              <body>
                <h1>Cairn Engine</h1>
                <script>var ignored = "should not appear";</script>
                <p>Builds an <a href="/docs/ranking.html">adaptive ranker</a>.</p>
                <a href="http://example.com/off" rel="nofollow">External</a>
              </body>
            </html>
        "#;
        let base = ParsedUrl::parse("http://127.0.0.1:8080/index.html").unwrap();
        let page = extract_html(html, Some(&base));
        assert_eq!(page.title, "Rust & Search");
        assert_eq!(page.description, "Adaptive pure Rust search engine.");
        assert_eq!(page.headings, "Cairn Engine");
        assert!(!page.body.contains("should not appear"));
        assert!(!page.body.contains("color: red"));
        assert_eq!(page.links.len(), 2);
        assert_eq!(page.links[0].url, "http://127.0.0.1:8080/docs/ranking.html");
        assert_eq!(page.links[0].anchor_text, "adaptive ranker");
        assert!(!page.links[0].nofollow);
        assert!(page.links[1].nofollow);
    }
}
