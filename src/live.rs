//! Zero-API-key multi-source live keyword web search & cross-provider relevance reranker.
//!
//! When Cairn's local learned index has sparse or partial matches, Cairn queries diverse
//! public web & knowledge sources concurrently under a shared deadline:
//!   - General web SERPs: DuckDuckGo HTML, Bing HTML, DuckDuckGo Lite, Mojeek HTML
//!   - Reference & instant facts: DuckDuckGo Instant Answer, Wikipedia Search/OpenSearch, Wikidata
//!   - Rich community & developer sources: Hacker News Algolia, GitHub Repos, MDN (web-dev queries)
//!
//! Every candidate is safety-checked via `inspect_url_safety`, deduplicated with multi-source
//! consensus boosting, filtered by core-token relevance (dropping off-topic / decoy hits),
//! reranked by exact-phrase + title/snippet/URL coverage + provider quality + domain diversity,
//! and ingested into Cairn's local BM25F + PageRank index so future queries improve over time.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::html::decode_entities;
use crate::http_client::{fetch, HttpConfig};
use crate::json::Json;
use crate::safety::inspect_url_safety;
use crate::url::{percent_decode, ParsedUrl};

const LIVE_TOTAL_DEADLINE: Duration = Duration::from_millis(4000);
const LIVE_PROVIDER_TIMEOUT: Duration = Duration::from_millis(2800);
const LIVE_GRACE_WINDOW: Duration = Duration::from_millis(550);
const LIVE_WORKER_THREADS: usize = 6;
const PROVIDER_CACHE_MAX_ENTRIES: usize = 64;
const PROVIDER_CACHE_TTL: Duration = Duration::from_secs(300);

type ProviderCacheMap = HashMap<String, (Instant, Vec<LiveSearchResult>)>;

fn provider_cache() -> &'static Mutex<ProviderCacheMap> {
    static CACHE: OnceLock<Mutex<ProviderCacheMap>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Clear the in-memory live provider response cache (used for tests or explicit refresh).
pub fn clear_live_provider_cache() {
    if let Ok(mut guard) = provider_cache().lock() {
        guard.clear();
    }
}

/// Single live web search result ready for display and automatic local indexing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveSearchResult {
    pub url: String,
    pub title: String,
    pub snippet: String,
    pub source: &'static str,
}

#[derive(Clone)]
struct SearchJob {
    prio: u8,
    url: String,
    cfg: HttpConfig,
    parser_id: u8,
    is_primary_web: bool,
}

/// Query public web & knowledge sources concurrently under a tight shared deadline (`4.0 s`),
/// filtering out off-topic hits and reranking merged candidates for precision and diversity.
pub fn live_keyword_search(query: &str, limit: usize) -> Vec<LiveSearchResult> {
    let cancel = AtomicBool::new(false);
    live_keyword_search_cancellable(query, limit, &cancel)
}

/// Cancellable, bounded-pool live search with query-keyed TTL caching.
pub fn live_keyword_search_cancellable(
    query: &str,
    limit: usize,
    cancel: &AtomicBool,
) -> Vec<LiveSearchResult> {
    let trimmed = query.trim();
    if trimmed.is_empty() || limit == 0 || cancel.load(Ordering::Acquire) {
        return Vec::new();
    }
    let cache_key = format!("{}|{limit}", trimmed.to_ascii_lowercase());
    if let Ok(guard) = provider_cache().lock()
        && let Some((ts, cached)) = guard.get(&cache_key)
        && ts.elapsed() < PROVIDER_CACHE_TTL
    {
        return cached.clone();
    }
    let encoded = percent_encode_component(trimmed);
    let core_terms = extract_core_terms(trimmed);
    let subject_query = if core_terms.is_empty() {
        trimmed.to_string()
    } else {
        core_terms.join(" ")
    };
    let subject_encoded = percent_encode_component(&subject_query);
    let is_web_dev = looks_like_web_dev_query(&core_terms);
    let is_tech = is_web_dev || looks_like_tech_query(&core_terms);

    let web_cfg = HttpConfig {
        user_agent: "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36"
            .to_string(),
        timeout: LIVE_PROVIDER_TIMEOUT,
        max_body_bytes: 1_800_000,
        max_redirects: 4,
        enable_openssl_tls: true,
        block_private_ips: true,
    };
    let api_cfg = HttpConfig {
        user_agent: "CairnSearch/0.7 (+https://github.com/kunalbuddhewar0235-sudo/cairn-search)"
            .to_string(),
        ..web_cfg.clone()
    };

    let mut jobs: Vec<SearchJob> = vec![
        SearchJob {
            prio: 0,
            url: format!("https://html.duckduckgo.com/html/?q={encoded}"),
            cfg: web_cfg.clone(),
            parser_id: 0,
            is_primary_web: true,
        },
        SearchJob {
            prio: 1,
            url: format!("https://www.bing.com/search?q={encoded}&setlang=en"),
            cfg: web_cfg.clone(),
            parser_id: 1,
            is_primary_web: true,
        },
        SearchJob {
            prio: 2,
            url: format!("https://lite.duckduckgo.com/lite/?q={encoded}"),
            cfg: web_cfg.clone(),
            parser_id: 2,
            is_primary_web: true,
        },
        SearchJob {
            prio: 3,
            url: format!("https://www.mojeek.com/search?q={encoded}"),
            cfg: web_cfg.clone(),
            parser_id: 3,
            is_primary_web: true,
        },
        SearchJob {
            prio: 4,
            url: format!(
                "https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1&skip_disambig=1"
            ),
            cfg: web_cfg,
            parser_id: 4,
            is_primary_web: false,
        },
        SearchJob {
            prio: 5,
            url: format!(
                "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={subject_encoded}&format=json&srlimit={}",
                limit.clamp(6, 10)
            ),
            cfg: api_cfg.clone(),
            parser_id: 5,
            is_primary_web: false,
        },
        SearchJob {
            prio: 6,
            url: format!(
                "https://en.wikipedia.org/w/api.php?action=opensearch&search={subject_encoded}&limit={}&format=json",
                limit.clamp(4, 6)
            ),
            cfg: api_cfg.clone(),
            parser_id: 6,
            is_primary_web: false,
        },
        SearchJob {
            prio: 7,
            url: format!(
                "https://www.wikidata.org/w/api.php?action=wbsearchentities&search={subject_encoded}&language=en&limit=5&format=json"
            ),
            cfg: api_cfg.clone(),
            parser_id: 7,
            is_primary_web: false,
        },
        SearchJob {
            prio: 8,
            url: format!(
                "https://hn.algolia.com/api/v1/search?query={subject_encoded}&tags=story&hitsPerPage=8"
            ),
            cfg: api_cfg.clone(),
            parser_id: 8,
            is_primary_web: false,
        },
    ];

    if is_tech {
        jobs.push(SearchJob {
            prio: 9,
            url: format!(
                "https://api.github.com/search/repositories?q={subject_encoded}&per_page=6&sort=stars"
            ),
            cfg: api_cfg.clone(),
            parser_id: 9,
            is_primary_web: false,
        });
    }
    if is_web_dev {
        jobs.push(SearchJob {
            prio: 10,
            url: format!("https://developer.mozilla.org/api/v1/search?q={subject_encoded}&size=5"),
            cfg: api_cfg,
            parser_id: 10,
            is_primary_web: false,
        });
    }

    // Pop highest-priority jobs first from the shared queue using a bounded worker pool.
    jobs.reverse();
    let total_jobs = jobs.len();
    let worker_count = total_jobs.min(LIVE_WORKER_THREADS);
    let queue = Arc::new(Mutex::new(jobs));
    let done_flag = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel::<(u8, bool, Vec<LiveSearchResult>)>();

    for _ in 0..worker_count {
        let q = Arc::clone(&queue);
        let tx = tx.clone();
        let done = Arc::clone(&done_flag);
        thread::spawn(move || loop {
            if done.load(Ordering::Acquire) {
                break;
            }
            let next_job = q.lock().ok().and_then(|mut g| g.pop());
            let Some(job) = next_job else { break };
            if done.load(Ordering::Acquire) {
                break;
            }
            let parsed = match fetch_url(&job.url, &job.cfg) {
                Ok(resp) if resp.status == 200 => {
                    let body = resp.text_lossy();
                    match job.parser_id {
                        0 => parse_ddg_html(&body),
                        1 => parse_bing_html(&body),
                        2 => parse_ddg_lite(&body),
                        3 => parse_mojeek_html(&body),
                        4 => parse_ddg_instant_json(&body),
                        5 => parse_wiki_query_json(&body),
                        6 => parse_wiki_opensearch_json(&body),
                        7 => parse_wikidata_search_json(&body),
                        8 => parse_hn_algolia_json(&body),
                        9 => parse_github_repos_json(&body),
                        _ => parse_mdn_search_json(&body),
                    }
                }
                _ => Vec::new(),
            };
            if tx.send((job.prio, job.is_primary_web, parsed)).is_err() {
                break;
            }
        });
    }
    drop(tx);

    let deadline = Instant::now() + LIVE_TOTAL_DEADLINE;
    let mut grace_deadline: Option<Instant> = None;
    let mut buckets: Vec<Vec<LiveSearchResult>> = Vec::with_capacity(total_jobs);
    let mut received = 0usize;
    let mut total_relevant = 0usize;

    while received < total_jobs {
        if cancel.load(Ordering::Acquire) {
            done_flag.store(true, Ordering::Release);
            return Vec::new();
        }
        let now = Instant::now();
        let active_deadline = grace_deadline.map_or(deadline, |g| g.min(deadline));
        if now >= active_deadline {
            break;
        }
        let wait = active_deadline
            .saturating_duration_since(now)
            .min(Duration::from_millis(120));
        match rx.recv_timeout(wait) {
            Ok((_prio, is_primary_web, items)) => {
                let relevant_in_batch = items
                    .iter()
                    .filter(|it| count_core_hits(it, &core_terms) > 0)
                    .count();
                total_relevant += relevant_in_batch;
                buckets.push(items);
                if grace_deadline.is_none()
                    && ((is_primary_web && relevant_in_batch >= 3) || total_relevant >= 8)
                {
                    grace_deadline = Some(Instant::now() + LIVE_GRACE_WINDOW);
                }
                received += 1;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    done_flag.store(true, Ordering::Release);

    let ranked = rank_and_merge_results(trimmed, buckets, limit, is_tech, is_web_dev);
    if !ranked.is_empty()
        && let Ok(mut guard) = provider_cache().lock()
    {
        if guard.len() >= PROVIDER_CACHE_MAX_ENTRIES {
            let now_i = Instant::now();
            guard.retain(|_, (ts, _)| now_i.duration_since(*ts) < PROVIDER_CACHE_TTL);
            if guard.len() >= PROVIDER_CACHE_MAX_ENTRIES {
                guard.clear();
            }
        }
        guard.insert(cache_key, (Instant::now(), ranked.clone()));
    }
    ranked
}

fn fetch_url(raw: &str, cfg: &HttpConfig) -> Result<crate::http_client::HttpResponse, String> {
    let parsed = ParsedUrl::parse(raw)?;
    fetch(&parsed, cfg)
}

/// Rank, deduplicate (with consensus boosting), drop off-topic results, and preserve domain diversity.
pub fn rank_and_merge_results(
    query: &str,
    buckets: Vec<Vec<LiveSearchResult>>,
    limit: usize,
    is_tech: bool,
    is_web_dev: bool,
) -> Vec<LiveSearchResult> {
    if limit == 0 {
        return Vec::new();
    }
    let query_low = query.trim().to_ascii_lowercase();
    let core_terms = extract_core_terms(query);
    let phrase = if core_terms.len() >= 2 {
        core_terms.join(" ")
    } else {
        query_low.clone()
    };

    struct Merged {
        result: LiveSearchResult,
        host: String,
        sources: HashSet<&'static str>,
        best_provider_score: f64,
        best_pos_bonus: f64,
    }

    let mut by_url: HashMap<String, Merged> = HashMap::new();

    for items in buckets {
        for (pos, item) in items.into_iter().enumerate() {
            let title = item.title.trim();
            if title.is_empty() || !inspect_url_safety(&item.url).safe_to_open {
                continue;
            }
            let Ok(parsed) = ParsedUrl::parse(&item.url) else {
                continue;
            };
            let canon = normalize_result_url(parsed.canonical());
            let host = parsed.host.to_ascii_lowercase();
            let snippet = item.snippet.trim();
            let prov_prior = provider_prior(item.source, is_tech, is_web_dev);
            let pos_bonus = 0.22 / (1.0 + pos as f64 * 0.28);

            if let Some(existing) = by_url.get_mut(&canon) {
                existing.sources.insert(item.source);
                if snippet.len() > existing.result.snippet.len() {
                    existing.result.snippet = snippet.to_string();
                }
                if title.len() > existing.result.title.len() && existing.result.title.len() < 16 {
                    existing.result.title = title.to_string();
                }
                if prov_prior > existing.best_provider_score {
                    existing.best_provider_score = prov_prior;
                    existing.result.source = item.source;
                }
                if pos_bonus > existing.best_pos_bonus {
                    existing.best_pos_bonus = pos_bonus;
                }
            } else {
                let mut sources = HashSet::new();
                sources.insert(item.source);
                by_url.insert(
                    canon.clone(),
                    Merged {
                        result: LiveSearchResult {
                            url: canon,
                            title: title.to_string(),
                            snippet: snippet.to_string(),
                            source: item.source,
                        },
                        host,
                        sources,
                        best_provider_score: prov_prior,
                        best_pos_bonus: pos_bonus,
                    },
                );
            }
        }
    }

    let mut scored: Vec<(f64, String, LiveSearchResult)> = Vec::with_capacity(by_url.len());
    for entry in by_url.into_values() {
        let title_low = entry.result.title.to_ascii_lowercase();
        let snip_low = entry.result.snippet.to_ascii_lowercase();
        let url_low = entry.result.url.to_ascii_lowercase();

        let (title_hits, snip_hits, url_hits, any_hits) =
            coverage_counts(&title_low, &snip_low, &url_low, &core_terms);

        if !core_terms.is_empty() && any_hits == 0 {
            continue;
        }

        let n_core = core_terms.len().max(1) as f64;
        let title_cov = title_hits as f64 / n_core;
        let snip_cov = snip_hits as f64 / n_core;
        let url_cov = url_hits as f64 / n_core;
        let any_cov = any_hits as f64 / n_core;

        let mut score = entry.best_provider_score + entry.best_pos_bonus;
        score += 1.20 * title_cov + 0.55 * snip_cov + 0.35 * url_cov + 0.90 * any_cov;

        if phrase.len() >= 4 {
            if title_low.contains(&phrase) || title_low.contains(&query_low) {
                score += 0.60;
            } else if snip_low.contains(&phrase) || snip_low.contains(&query_low) {
                score += 0.28;
            }
        }
        // Consensus bonus when multiple independent providers agree on the same URL.
        if entry.sources.len() > 1 {
            score += 0.28 * (entry.sources.len() - 1) as f64;
        }
        // Prefer richer snippets over bare links.
        let slen = entry.result.snippet.len();
        if slen >= 50 {
            score += 0.08;
        } else if slen == 0 {
            score -= 0.08;
        }
        // Penalize partial matches when multi-word queries have fuller alternatives.
        if core_terms.len() >= 2 && any_cov < 0.5 {
            score *= 0.20;
        } else if core_terms.len() >= 2 && any_cov < 1.0 {
            score *= 0.78;
        }

        scored.push((score, entry.host, entry.result));
    }

    // Greedy diversity-aware selection so one domain does not crowd out all slots.
    let mut host_counts: HashMap<String, usize> = HashMap::new();
    let mut out: Vec<LiveSearchResult> = Vec::with_capacity(limit);
    while out.len() < limit && !scored.is_empty() {
        let mut best_idx = 0usize;
        let mut best_eff = f64::NEG_INFINITY;
        for (i, (raw_score, host, _)) in scored.iter().enumerate() {
            let used = *host_counts.get(host).unwrap_or(&0) as i32;
            let div = if used >= 3 && scored.len() > limit - out.len() {
                0.28
            } else {
                0.76_f64.powi(used)
            };
            let eff = *raw_score * div;
            if eff > best_eff {
                best_eff = eff;
                best_idx = i;
            }
        }
        let (_s, host, res) = scored.swap_remove(best_idx);
        *host_counts.entry(host).or_insert(0) += 1;
        out.push(res);
    }
    out
}

fn normalize_result_url(canon: String) -> String {
    let mut out = if let Some(rest) = canon.strip_prefix("https://m.wikipedia.org/") {
        format!("https://en.wikipedia.org/{rest}")
    } else if let Some(rest) = canon.strip_prefix("http://m.wikipedia.org/") {
        format!("https://en.wikipedia.org/{rest}")
    } else {
        canon
    };
    if out.ends_with('/') {
        let slash_count = out.bytes().filter(|&b| b == b'/').count();
        if slash_count > 3 {
            out.pop();
        }
    }
    out
}

fn provider_prior(source: &'static str, is_tech: bool, is_web_dev: bool) -> f64 {
    match source {
        "ddg" => 0.48,
        "bing" => 0.42,
        "ddg-lite" => 0.42,
        "mojeek" => 0.40,
        "ddg-instant" => 0.44,
        "wikipedia" => 0.36,
        "mdn" => {
            if is_web_dev {
                0.46
            } else {
                0.20
            }
        }
        "hn" => {
            if is_tech {
                0.34
            } else {
                0.20
            }
        }
        "github" => {
            if is_tech {
                0.32
            } else {
                0.14
            }
        }
        "wikidata" => 0.22,
        _ => 0.20,
    }
}

fn extract_core_terms(query: &str) -> Vec<String> {
    const STOP: &[&str] = &[
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "in", "for", "on",
        "with", "at", "by", "from", "as", "or", "and", "not", "it", "its", "this", "that", "how",
        "what", "why", "when", "where", "who", "which", "can", "could", "should", "do", "does",
        "did", "will", "would", "best", "top", "good", "vs", "me", "my", "you", "your", "i",
        "about", "into",
    ];
    let mut all = Vec::new();
    let mut core = Vec::new();
    for raw in query.split(|c: char| !c.is_alphanumeric() && c != '+' && c != '#') {
        let tok = raw.trim().to_ascii_lowercase();
        if tok.len() < 2 {
            continue;
        }
        if !all.contains(&tok) {
            all.push(tok.clone());
        }
        if !STOP.contains(&tok.as_str()) && !core.contains(&tok) {
            core.push(tok);
        }
    }
    if core.is_empty() {
        all
    } else {
        core
    }
}

fn term_matches(haystack: &str, term: &str) -> bool {
    if haystack.contains(term) {
        return true;
    }
    if term.len() >= 5 {
        let stem = if let Some(s) = term.strip_suffix("ing") {
            s
        } else if let Some(s) = term.strip_suffix("ed") {
            s
        } else if let Some(s) = term.strip_suffix('s') {
            s
        } else {
            term
        };
        if stem.len() >= 4 && haystack.contains(stem) {
            return true;
        }
    }
    false
}

fn coverage_counts(title: &str, snip: &str, url: &str, core: &[String]) -> (usize, usize, usize, usize) {
    let (mut t, mut s, mut u, mut any) = (0usize, 0usize, 0usize, 0usize);
    for term in core {
        let tm = term_matches(title, term);
        let sm = term_matches(snip, term);
        let um = term_matches(url, term);
        if tm {
            t += 1;
        }
        if sm {
            s += 1;
        }
        if um {
            u += 1;
        }
        if tm || sm || um {
            any += 1;
        }
    }
    (t, s, u, any)
}

fn count_core_hits(item: &LiveSearchResult, core: &[String]) -> usize {
    if core.is_empty() {
        return usize::from(!item.title.trim().is_empty());
    }
    let t = item.title.to_ascii_lowercase();
    let s = item.snippet.to_ascii_lowercase();
    let u = item.url.to_ascii_lowercase();
    coverage_counts(&t, &s, &u, core).3
}

fn looks_like_web_dev_query(terms: &[String]) -> bool {
    const WEB: &[&str] = &[
        "html", "css", "js", "javascript", "typescript", "dom", "flexbox", "flex", "grid", "svg",
        "canvas", "webgl", "fetch", "cors", "http", "https", "aria", "browser", "webview",
        "mdn", "promise", "async", "cookie", "cookies", "indexeddb", "websocket", "webrtc",
    ];
    terms.iter().any(|t| WEB.contains(&t.as_str()))
}

fn looks_like_tech_query(terms: &[String]) -> bool {
    const TECH: &[&str] = &[
        "rust", "python", "java", "kotlin", "swift", "golang", "go", "c++", "cpp", "csharp",
        "node", "react", "vue", "svelte", "angular", "linux", "android", "ios", "docker",
        "kubernetes", "git", "github", "api", "sql", "postgres", "sqlite", "redis", "json",
        "regex", "compiler", "algorithm", "programming", "code", "framework", "library", "sdk",
        "cli", "app", "software", "open", "kernel", "cpu", "gpu", "ai", "llm", "neural", "wasm",
    ];
    terms.iter().any(|t| TECH.contains(&t.as_str()))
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

/// Parse Bing HTML organic results (`<li class="b_algo"` blocks).
pub fn parse_bing_html(html: &str) -> Vec<LiveSearchResult> {
    let mut results = Vec::new();
    let mut parts = html.split("<li class=\"b_algo\"");
    let _ = parts.next();
    for block in parts {
        let block_end = block.find("</li>").unwrap_or(block.len().min(6000));
        let item = &block[..block_end];
        if item.contains("b_ad") || item.contains("aclick?") {
            continue;
        }
        // Locate organic title link inside b_algoheader or <h2>.
        let anchor_src = item
            .find("class=\"b_algoheader\"")
            .map(|i| &item[i..])
            .or_else(|| item.find("<h2").map(|i| &item[i..]));
        let Some(seg) = anchor_src else {
            continue;
        };
        let Some(a_rel) = seg.find("<a ") else {
            continue;
        };
        let a_start = a_rel;
        let Some(tag_end_rel) = seg[a_start..].find('>') else {
            continue;
        };
        let open_tag = &seg[a_start..a_start + tag_end_rel + 1];
        let body_start = a_start + tag_end_rel + 1;
        let Some(close_rel) = seg[body_start..].find("</a>") else {
            continue;
        };
        let raw_title = &seg[body_start..body_start + close_rel];
        let Some(raw_href) = extract_attr(open_tag, "href") else {
            continue;
        };
        let Some(url) = unwrap_bing_redirect(&raw_href) else {
            continue;
        };
        let title = clean_html_text(raw_title);
        if title.is_empty() {
            continue;
        }

        let snippet = extract_between_tag(item, "class=\"b_lineclamp", "</p>")
            .or_else(|| {
                item.find("class=\"b_caption\"")
                    .and_then(|ci| extract_between_tag(&item[ci..], "<p", "</p>"))
            })
            .unwrap_or_default();

        results.push(LiveSearchResult {
            url,
            title,
            snippet,
            source: "bing",
        });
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

/// Parse Wikidata `action=wbsearchentities` JSON.
pub fn parse_wikidata_search_json(raw: &str) -> Vec<LiveSearchResult> {
    let Ok(json) = Json::parse(raw) else {
        return Vec::new();
    };
    let Some(items) = json.get("search").and_then(Json::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| {
            let desc = item.get("description").and_then(Json::as_str).unwrap_or("").trim();
            if desc.is_empty() || desc.to_ascii_lowercase().contains("wikimedia disambiguation") {
                return None;
            }
            let label = item
                .get("label")
                .and_then(Json::as_str)
                .or_else(|| item.get("title").and_then(Json::as_str))?
                .trim();
            let raw_url = item.get("url").and_then(Json::as_str)?.trim();
            let url = if raw_url.starts_with("//") {
                format!("https:{raw_url}")
            } else if raw_url.starts_with("https://") || raw_url.starts_with("http://") {
                raw_url.to_string()
            } else {
                return None;
            };
            Some(LiveSearchResult {
                url,
                title: label.to_string(),
                snippet: desc.to_string(),
                source: "wikidata",
            })
        })
        .collect()
}

/// Parse Hacker News Algolia `api/v1/search` JSON.
pub fn parse_hn_algolia_json(raw: &str) -> Vec<LiveSearchResult> {
    let Ok(json) = Json::parse(raw) else {
        return Vec::new();
    };
    let Some(hits) = json.get("hits").and_then(Json::as_array) else {
        return Vec::new();
    };
    hits.iter()
        .filter_map(|hit| {
            let title = hit.get("title").and_then(Json::as_str)?.trim();
            let url = hit.get("url").and_then(Json::as_str)?.trim();
            if title.is_empty() || (!url.starts_with("https://") && !url.starts_with("http://")) {
                return None;
            }
            let pts = hit.get("points").and_then(Json::as_f64).unwrap_or(0.0) as u64;
            let comments = hit.get("num_comments").and_then(Json::as_f64).unwrap_or(0.0) as u64;
            let snippet = match hit.get("story_text").and_then(Json::as_str) {
                Some(txt) if !txt.trim().is_empty() => clean_html_text(txt),
                _ => {
                    if pts > 0 {
                        format!("{title} — referenced on Hacker News ({pts} points, {comments} comments).")
                    } else {
                        format!("{title} — web article indexed via Hacker News.")
                    }
                }
            };
            Some(LiveSearchResult {
                url: url.to_string(),
                title: title.to_string(),
                snippet,
                source: "hn",
            })
        })
        .collect()
}

/// Parse GitHub `search/repositories` JSON.
pub fn parse_github_repos_json(raw: &str) -> Vec<LiveSearchResult> {
    let Ok(json) = Json::parse(raw) else {
        return Vec::new();
    };
    let Some(items) = json.get("items").and_then(Json::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| {
            let full_name = item.get("full_name").and_then(Json::as_str)?.trim();
            let url = item.get("html_url").and_then(Json::as_str)?.trim();
            let desc = item
                .get("description")
                .and_then(Json::as_str)
                .unwrap_or("")
                .trim();
            let stars = item
                .get("stargazers_count")
                .and_then(Json::as_f64)
                .unwrap_or(0.0) as u64;
            let lang = item
                .get("language")
                .and_then(Json::as_str)
                .unwrap_or("")
                .trim();
            let mut snippet = desc.to_string();
            if !snippet.is_empty() {
                snippet.push(' ');
            }
            if !lang.is_empty() {
                snippet.push_str(&format!("[{lang} · {stars} stars on GitHub]"));
            } else {
                snippet.push_str(&format!("[{stars} stars on GitHub]"));
            }
            Some(LiveSearchResult {
                url: url.to_string(),
                title: full_name.to_string(),
                snippet,
                source: "github",
            })
        })
        .collect()
}

/// Parse MDN Web Docs `api/v1/search` JSON.
pub fn parse_mdn_search_json(raw: &str) -> Vec<LiveSearchResult> {
    let Ok(json) = Json::parse(raw) else {
        return Vec::new();
    };
    let Some(docs) = json.get("documents").and_then(Json::as_array) else {
        return Vec::new();
    };
    docs.iter()
        .filter_map(|d| {
            let title = d.get("title").and_then(Json::as_str)?.trim();
            let path = d.get("mdn_url").and_then(Json::as_str)?.trim();
            if !path.starts_with('/') {
                return None;
            }
            let summary = d.get("summary").and_then(Json::as_str).unwrap_or("").trim();
            Some(LiveSearchResult {
                url: format!("https://developer.mozilla.org{path}"),
                title: format!("{title} — MDN Web Docs"),
                snippet: summary.to_string(),
                source: "mdn",
            })
        })
        .collect()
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

fn unwrap_bing_redirect(raw_href: &str) -> Option<String> {
    let href = decode_entities(raw_href.trim());
    if !href.starts_with("http://") && !href.starts_with("https://") {
        return None;
    }
    if href.contains("bing.com/ck/a")
        && let Some((_, q)) = href.split_once('?')
    {
        for part in q.split('&') {
            if let Some(val) = part.strip_prefix("u=") {
                let encoded = val.strip_prefix("a1").unwrap_or(val);
                if let Some(bytes) = base64url_decode(encoded)
                    && let Ok(decoded) = String::from_utf8(bytes)
                    && (decoded.starts_with("https://") || decoded.starts_with("http://"))
                {
                    return Some(decoded);
                }
            }
        }
        return None;
    }
    if href.contains("bing.com/aclick") || href.contains("bing.com/search") {
        return None;
    }
    Some(href)
}

fn base64url_decode(input: &str) -> Option<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'-' | b'+' => Some(62),
            b'_' | b'/' => Some(63),
            _ => None,
        }
    }
    let clean = input.trim_end_matches('=');
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for &b in clean.as_bytes() {
        buf = (buf << 6) | u32::from(val(b)?);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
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

fn extract_between_tag(html: &str, open_marker: &str, close_tag: &str) -> Option<String> {
    let idx = html.find(open_marker)?;
    let open_end = html[idx..].find('>')? + idx + 1;
    let end = html[open_end..].find(close_tag)? + open_end;
    let txt = clean_html_text(&html[open_end..end]);
    if txt.is_empty() { None } else { Some(txt) }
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
    fn parses_bing_html_and_base64_redirect() {
        // https://example.org/pasta -> aHR0cHM6Ly9leGFtcGxlLm9yZy9wYXN0YQ
        let sample = r#"
        <ul>
        <li class="b_algo"><div class="b_algoheader"><a href="https://www.bing.com/ck/a?!&amp;u=a1aHR0cHM6Ly9leGFtcGxlLm9yZy9wYXN0YQ&amp;ntb=1"><h2>Best Pasta Recipe</h2></a></div>
        <div class="b_caption"><p class="b_lineclamp2">Simple authentic <strong>pasta</strong> recipe in 20 minutes.</p></div></li>
        </ul>"#;
        let items = parse_bing_html(sample);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].url, "https://example.org/pasta");
        assert_eq!(items[0].title, "Best Pasta Recipe");
        assert!(items[0].snippet.contains("20 minutes"));
    }

    #[test]
    fn parses_wiki_opensearch_json() {
        let sample = r#"["rust",["Rust (programming language)"],["Systems language"],["https://en.wikipedia.org/wiki/Rust_(programming_language)"]]"#;
        let items = parse_wiki_opensearch_json(sample);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].title, "Rust (programming language)");
        assert_eq!(items[0].snippet, "Systems language");
    }

    #[test]
    fn parses_hn_github_mdn_and_wikidata_json() {
        let hn = r#"{"hits":[{"title":"Rust 1.90","url":"https://blog.rust-lang.org/1.90","points":420,"num_comments":120}]}"#;
        let hn_res = parse_hn_algolia_json(hn);
        assert_eq!(hn_res.len(), 1);
        assert!(hn_res[0].snippet.contains("420 points"));

        let gh = r#"{"items":[{"full_name":"tokio-rs/tokio","html_url":"https://github.com/tokio-rs/tokio","description":"Async runtime for Rust","stargazers_count":28000,"language":"Rust"}]}"#;
        let gh_res = parse_github_repos_json(gh);
        assert_eq!(gh_res.len(), 1);
        assert!(gh_res[0].snippet.contains("Rust · 28000 stars"));

        let mdn = r#"{"documents":[{"title":"Flexbox","mdn_url":"/en-US/docs/CSS/Flexbox","summary":"Layout method."}]}"#;
        let mdn_res = parse_mdn_search_json(mdn);
        assert_eq!(mdn_res.len(), 1);
        assert_eq!(mdn_res[0].url, "https://developer.mozilla.org/en-US/docs/CSS/Flexbox");

        let wd = r#"{"search":[{"label":"Rust","description":"memory-safe programming language","url":"//www.wikidata.org/wiki/Q575650"},{"label":"Foo","description":"Wikimedia disambiguation page","url":"//www.wikidata.org/wiki/Q1"}]}"#;
        let wd_res = parse_wikidata_search_json(wd);
        assert_eq!(wd_res.len(), 1);
        assert_eq!(wd_res[0].url, "https://www.wikidata.org/wiki/Q575650");
    }

    #[test]
    fn reranker_drops_off_topic_and_boosts_consensus_and_relevance() {
        let bing_items = vec![
            LiveSearchResult {
                url: "https://nl.example/best".into(),
                title: "Gemeente Best".into(),
                snippet: "Dutch municipality in North Brabant.".into(),
                source: "bing",
            },
            LiveSearchResult {
                url: "https://cook.example/pasta".into(),
                title: "Best Pasta Recipe Guide".into(),
                snippet: "Authentic Italian pasta recipe with tomato sauce.".into(),
                source: "bing",
            },
        ];
        let wiki_items = vec![LiveSearchResult {
            url: "https://en.wikipedia.org/wiki/Pasta".into(),
            title: "Pasta".into(),
            snippet: "Pasta is a type of food made from durum wheat.".into(),
            source: "wikipedia",
        }];
        let ddg_items = vec![LiveSearchResult {
            url: "https://cook.example/pasta/".into(),
            title: "Pasta Recipe".into(),
            snippet: "Authentic Italian pasta recipe with garlic and fresh basil.".into(),
            source: "ddg",
        }];
        let ranked = rank_and_merge_results(
            "best pasta recipe",
            vec![bing_items, wiki_items, ddg_items],
            5,
            false,
            false,
        );
        assert_eq!(ranked.len(), 2, "off-topic 'Gemeente Best' must be dropped");
        assert_eq!(ranked[0].url, "https://cook.example/pasta");
        assert!(ranked[0].snippet.contains("basil"));
    }
}
