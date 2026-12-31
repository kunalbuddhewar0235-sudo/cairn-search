//! Concurrent polite web crawler with adaptive priority frontier,
//! robots.txt compliance, XML sitemap discovery, conditional GET (`ETag` /
//! `If-Modified-Since`), per-host throttling, and 7-band LSH SimHash deduplication.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::html::{ExtractedLink, extract_html};
use crate::http_client::{ConditionalHeaders, HttpConfig, fetch, fetch_conditional};
use crate::robots::RobotsPolicy;
use crate::sitemap::fetch_sitemap_urls;
use crate::text::{hamming_distance, simhash64};
use crate::url::ParsedUrl;

const SIMHASH_DUP_THRESHOLD: u32 = 6;
const LSH_BANDS: usize = 7;

/// Optional cached HTTP validators per canonical URL (`(etag, last_modified)`).
pub type UrlValidators = HashMap<String, (Option<String>, Option<String>)>;

/// Crawl job parameters.
#[derive(Debug, Clone)]
pub struct CrawlConfig {
    pub max_pages: usize,
    pub max_depth: usize,
    pub threads: usize,
    pub politeness_delay: Duration,
    pub same_domain: bool,
    pub respect_robots: bool,
    pub discover_sitemaps: bool,
    pub http: HttpConfig,
}

impl Default for CrawlConfig {
    fn default() -> Self {
        Self {
            max_pages: 40,
            max_depth: 3,
            threads: 4,
            politeness_delay: Duration::from_millis(120),
            same_domain: true,
            respect_robots: true,
            discover_sitemaps: true,
            http: HttpConfig::default(),
        }
    }
}

/// A crawled and parsed web page ready for indexing.
#[derive(Debug, Clone)]
pub struct CrawledPage {
    pub url: String,
    pub title: String,
    pub description: String,
    pub headings: String,
    pub body: String,
    pub links: Vec<ExtractedLink>,
    pub content_hash: u64,
    pub fetched_at: u64,
    pub status: u16,
    pub depth: usize,
    pub etag: Option<String>,
    pub last_modified: Option<String>,
}

/// Summary report returned after a crawl completes.
#[derive(Debug, Clone)]
pub struct CrawlReport {
    pub pages: Vec<CrawledPage>,
    pub pages_indexed: usize,
    pub pages_failed: usize,
    pub robots_blocked: usize,
    pub duplicates_skipped: usize,
    pub not_modified_skipped: usize,
    pub sitemap_urls_found: usize,
    pub elapsed_ms: u64,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone)]
struct SimHashLsh {
    hashes: Vec<u64>,
    bands: [HashMap<u16, Vec<usize>>; LSH_BANDS],
}

impl Default for SimHashLsh {
    fn default() -> Self {
        Self {
            hashes: Vec::new(),
            bands: std::array::from_fn(|_| HashMap::new()),
        }
    }
}

impl SimHashLsh {
    fn band_key(hash: u64, band: usize) -> u16 {
        ((hash >> (band * 9)) & 0x1ff) as u16
    }

    fn contains_near_dup(&self, hash: u64, threshold: u32) -> bool {
        if hash == 0 {
            return false;
        }
        let mut checked = HashSet::new();
        for band in 0..LSH_BANDS {
            let key = Self::band_key(hash, band);
            if let Some(indices) = self.bands[band].get(&key) {
                for &idx in indices {
                    if checked.insert(idx) && hamming_distance(self.hashes[idx], hash) <= threshold
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn insert(&mut self, hash: u64) {
        if hash == 0 {
            return;
        }
        let idx = self.hashes.len();
        self.hashes.push(hash);
        for (band, bucket_map) in self.bands.iter_mut().enumerate() {
            let key = Self::band_key(hash, band);
            bucket_map.entry(key).or_default().push(idx);
        }
    }
}

#[derive(Debug, Clone)]
struct FrontierEntry {
    url: ParsedUrl,
    depth: usize,
    priority_bits: u64,
}

impl FrontierEntry {
    fn new(url: ParsedUrl, depth: usize, priority: f64) -> Self {
        Self {
            url,
            depth,
            priority_bits: priority.max(0.0).to_bits(),
        }
    }

    fn priority(&self) -> f64 {
        f64::from_bits(self.priority_bits)
    }
}

impl Eq for FrontierEntry {}

impl PartialEq for FrontierEntry {
    fn eq(&self, other: &Self) -> bool {
        self.priority_bits == other.priority_bits && self.url == other.url
    }
}

impl Ord for FrontierEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority()
            .total_cmp(&other.priority())
            .then_with(|| other.depth.cmp(&self.depth))
    }
}

impl PartialOrd for FrontierEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct SharedState {
    frontier: BinaryHeap<FrontierEntry>,
    seen: HashSet<String>,
    indexed_urls: HashSet<String>,
    in_flight: usize,
    fetched_count: usize,
    simhashes: SimHashLsh,
    robots_cache: HashMap<String, RobotsPolicy>,
    sitemaps_checked: HashSet<String>,
    last_host_hit: HashMap<String, Instant>,
    pages: Vec<CrawledPage>,
    pages_failed: usize,
    robots_blocked: usize,
    duplicates_skipped: usize,
    not_modified_skipped: usize,
    sitemap_urls_found: usize,
    errors: Vec<String>,
}

/// Run a polite concurrent crawl starting from `seeds`.
pub fn crawl(
    seeds: &[String],
    config: &CrawlConfig,
    url_priorities: &HashMap<String, f64>,
) -> CrawlReport {
    crawl_with_validators(seeds, config, url_priorities, &UrlValidators::new())
}

/// Run a polite concurrent crawl reusing existing `ETag`/`Last-Modified` validators for 304 skips.
pub fn crawl_with_validators(
    seeds: &[String],
    config: &CrawlConfig,
    url_priorities: &HashMap<String, f64>,
    validators: &UrlValidators,
) -> CrawlReport {
    let start = Instant::now();
    if config.max_pages == 0 || seeds.is_empty() {
        return CrawlReport {
            pages: Vec::new(),
            pages_indexed: 0,
            pages_failed: 0,
            robots_blocked: 0,
            duplicates_skipped: 0,
            not_modified_skipped: 0,
            sitemap_urls_found: 0,
            elapsed_ms: 0,
            errors: Vec::new(),
        };
    }

    let mut allowed_hosts = HashSet::new();
    let mut initial = SharedState {
        frontier: BinaryHeap::new(),
        seen: HashSet::new(),
        indexed_urls: HashSet::new(),
        in_flight: 0,
        fetched_count: 0,
        simhashes: SimHashLsh::default(),
        robots_cache: HashMap::new(),
        sitemaps_checked: HashSet::new(),
        last_host_hit: HashMap::new(),
        pages: Vec::new(),
        pages_failed: 0,
        robots_blocked: 0,
        duplicates_skipped: 0,
        not_modified_skipped: 0,
        sitemap_urls_found: 0,
        errors: Vec::new(),
    };

    for seed in seeds {
        match ParsedUrl::parse(seed) {
            Ok(parsed) => {
                allowed_hosts.insert(parsed.host.trim_end_matches('.').to_string());
                let canon = parsed.canonical();
                if initial.seen.insert(canon.clone()) {
                    let learn_boost = url_priorities.get(&canon).copied().unwrap_or(0.0);
                    initial
                        .frontier
                        .push(FrontierEntry::new(parsed, 0, 10.0 + learn_boost));
                }
            }
            Err(e) => {
                initial.pages_failed += 1;
                initial.errors.push(format!("invalid seed '{seed}': {e}"));
            }
        }
    }

    let worker_count = config.threads.clamp(1, 16);
    let pair = Arc::new((Mutex::new(initial), Condvar::new()));
    let allowed_hosts = Arc::new(allowed_hosts);
    let cfg = Arc::new(config.clone());
    let priorities = Arc::new(url_priorities.clone());
    let vals = Arc::new(validators.clone());

    let mut handles = Vec::with_capacity(worker_count);
    for _ in 0..worker_count {
        let pair = Arc::clone(&pair);
        let allowed_hosts = Arc::clone(&allowed_hosts);
        let cfg = Arc::clone(&cfg);
        let priorities = Arc::clone(&priorities);
        let vals = Arc::clone(&vals);

        handles.push(thread::spawn(move || {
            loop {
                let entry = {
                    let (lock, cvar) = &*pair;
                    let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if state.fetched_count >= cfg.max_pages {
                            return;
                        }
                        if let Some(next) = state.frontier.pop() {
                            if state.fetched_count + state.in_flight >= cfg.max_pages {
                                state.frontier.push(next);
                                if state.in_flight == 0 {
                                    return;
                                }
                                let wait_res = cvar.wait_timeout(state, Duration::from_millis(50));
                                state = wait_res.unwrap_or_else(|e| e.into_inner()).0;
                                continue;
                            }
                            state.in_flight += 1;
                            break next;
                        }
                        if state.in_flight == 0 {
                            return;
                        }
                        let wait_res = cvar.wait_timeout(state, Duration::from_millis(50));
                        state = wait_res.unwrap_or_else(|e| e.into_inner()).0;
                    }
                };

                let result = process_url(&entry, &pair, &cfg, &allowed_hosts, &priorities, &vals);

                let (lock, cvar) = &*pair;
                let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
                state.in_flight = state.in_flight.saturating_sub(1);

                match result {
                    UrlOutcome::Indexed(page) => {
                        if !state.indexed_urls.insert(page.url.clone()) {
                            state.duplicates_skipped += 1;
                        } else {
                            state.seen.insert(page.url.clone());
                            if state
                                .simhashes
                                .contains_near_dup(page.content_hash, SIMHASH_DUP_THRESHOLD)
                            {
                                state.duplicates_skipped += 1;
                            } else {
                                state.simhashes.insert(page.content_hash);
                                if entry.depth < cfg.max_depth {
                                    for link in &page.links {
                                        if link.nofollow {
                                            continue;
                                        }
                                        let Ok(target) = ParsedUrl::parse(&link.url) else {
                                            continue;
                                        };
                                        if cfg.same_domain
                                            && !allowed_hosts
                                                .contains(target.host.trim_end_matches('.'))
                                        {
                                            continue;
                                        }
                                        if looks_like_binary(&target.path) {
                                            continue;
                                        }
                                        let canon = target.canonical();
                                        if state.seen.insert(canon.clone()) {
                                            let depth_score =
                                                4.0 / (1.0 + (entry.depth + 1) as f64);
                                            let shallow_bonus =
                                                1.0 / (1.0 + target.path_depth() as f64 * 0.25);
                                            let learn_boost =
                                                priorities.get(&canon).copied().unwrap_or(0.0);
                                            state.frontier.push(FrontierEntry::new(
                                                target,
                                                entry.depth + 1,
                                                depth_score + shallow_bonus + learn_boost,
                                            ));
                                        }
                                    }
                                }
                                state.fetched_count += 1;
                                state.pages.push(page);
                            }
                        }
                    }
                    UrlOutcome::NotModified => {
                        state.not_modified_skipped += 1;
                    }
                    UrlOutcome::RobotsBlocked => {
                        state.robots_blocked += 1;
                    }
                    UrlOutcome::SkippedNonHtml => {}
                    UrlOutcome::Failed(err) => {
                        state.pages_failed += 1;
                        if state.errors.len() < 32 {
                            state.errors.push(err);
                        }
                    }
                }
                cvar.notify_all();
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }

    let (lock, _) = &*pair;
    let state = lock.lock().unwrap_or_else(|e| e.into_inner());
    CrawlReport {
        pages_indexed: state.pages.len(),
        pages: state.pages.clone(),
        pages_failed: state.pages_failed,
        robots_blocked: state.robots_blocked,
        duplicates_skipped: state.duplicates_skipped,
        not_modified_skipped: state.not_modified_skipped,
        sitemap_urls_found: state.sitemap_urls_found,
        elapsed_ms: start.elapsed().as_millis() as u64,
        errors: state.errors.clone(),
    }
}

enum UrlOutcome {
    Indexed(CrawledPage),
    NotModified,
    RobotsBlocked,
    SkippedNonHtml,
    Failed(String),
}

fn process_url(
    entry: &FrontierEntry,
    pair: &Arc<(Mutex<SharedState>, Condvar)>,
    cfg: &CrawlConfig,
    allowed_hosts: &HashSet<String>,
    priorities: &HashMap<String, f64>,
    validators: &UrlValidators,
) -> UrlOutcome {
    let origin = entry.url.origin();
    let host_key = entry.url.host_key();

    let (robots_delay, robots_sitemaps) = if cfg.respect_robots {
        let cached = {
            let (lock, _) = &**pair;
            let state = lock.lock().unwrap_or_else(|e| e.into_inner());
            state.robots_cache.get(&origin).cloned()
        };
        let policy = match cached {
            Some(p) => p,
            None => {
                let robots_url = entry.url.robots_url();
                let fetched = match fetch(&robots_url, &cfg.http) {
                    Ok(resp) if (200..300).contains(&resp.status) => {
                        RobotsPolicy::parse(&resp.text_lossy(), "cairn")
                    }
                    _ => RobotsPolicy::allow_all(),
                };
                let (lock, _) = &**pair;
                let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
                state.robots_cache.insert(origin.clone(), fetched.clone());
                fetched
            }
        };
        if !policy.is_allowed(&entry.url.request_target()) {
            return UrlOutcome::RobotsBlocked;
        }
        (policy.crawl_delay, policy.sitemaps)
    } else {
        (None, Vec::new())
    };

    // Discover XML sitemap URLs once per origin and seed them into the frontier.
    if cfg.discover_sitemaps {
        let should_check = {
            let (lock, _) = &**pair;
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            state.sitemaps_checked.insert(origin.clone())
        };
        if should_check {
            let mut sitemap_targets = robots_sitemaps;
            let default_sm = format!("{origin}/sitemap.xml");
            if !sitemap_targets.contains(&default_sm) {
                sitemap_targets.push(default_sm);
            }
            let max_from_sm = (cfg.max_pages * 2).min(200);
            let mut discovered = Vec::new();
            for sm in sitemap_targets.into_iter().take(2) {
                discovered.extend(fetch_sitemap_urls(&sm, &cfg.http, max_from_sm));
                if discovered.len() >= max_from_sm {
                    break;
                }
            }
            if !discovered.is_empty() {
                let (lock, _) = &**pair;
                let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
                for item in discovered {
                    let Ok(target) = ParsedUrl::parse(&item.url) else {
                        continue;
                    };
                    if cfg.same_domain && !allowed_hosts.contains(target.host.trim_end_matches('.'))
                    {
                        continue;
                    }
                    if looks_like_binary(&target.path) {
                        continue;
                    }
                    let canon = target.canonical();
                    if state.seen.insert(canon.clone()) {
                        let learn_boost = priorities.get(&canon).copied().unwrap_or(0.0);
                        state.frontier.push(FrontierEntry::new(
                            target,
                            1,
                            5.0 + item.priority * 3.0 + learn_boost,
                        ));
                        state.sitemap_urls_found += 1;
                    }
                }
            }
        }
    }

    let effective_delay = robots_delay
        .map(|d| d.max(cfg.politeness_delay))
        .unwrap_or(cfg.politeness_delay);
    let wait_dur = {
        let (lock, _) = &**pair;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let next_allowed = state
            .last_host_hit
            .get(&host_key)
            .map(|&prev| prev + effective_delay)
            .unwrap_or(now);
        if next_allowed > now {
            state.last_host_hit.insert(host_key, next_allowed);
            next_allowed - now
        } else {
            state.last_host_hit.insert(host_key, now);
            Duration::ZERO
        }
    };
    if !wait_dur.is_zero() {
        thread::sleep(wait_dur);
    }

    let cond = validators
        .get(&entry.url.canonical())
        .map(|(etag, lm)| ConditionalHeaders {
            if_none_match: etag.clone(),
            if_modified_since: lm.clone(),
        })
        .unwrap_or_default();

    let resp = match fetch_conditional(&entry.url, &cfg.http, &cond) {
        Ok(r) => r,
        Err(e) => return UrlOutcome::Failed(format!("{}: {e}", entry.url)),
    };

    if resp.status == 304 {
        return UrlOutcome::NotModified;
    }
    if !(200..300).contains(&resp.status) {
        return UrlOutcome::Failed(format!("{}: HTTP {}", entry.url, resp.status));
    }
    if !resp.is_text() {
        return UrlOutcome::SkippedNonHtml;
    }

    let raw_text = resp.text_lossy();
    let extracted = if resp.is_html() {
        extract_html(&raw_text, Some(&resp.final_url))
    } else {
        crate::html::ExtractedPage {
            title: entry.url.path.clone(),
            description: raw_text.chars().take(180).collect(),
            headings: String::new(),
            body: raw_text,
            links: Vec::new(),
            canonical_url: None,
            noindex: false,
            nofollow: false,
        }
    };

    if extracted.noindex {
        return UrlOutcome::RobotsBlocked;
    }

    let links = if extracted.nofollow {
        Vec::new()
    } else {
        extracted.links
    };

    let canonical_url = extracted
        .canonical_url
        .unwrap_or_else(|| resp.final_url.canonical());
    let content_hash = simhash64(&format!("{} {}", extracted.title, extracted.body));
    let fetched_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    UrlOutcome::Indexed(CrawledPage {
        url: canonical_url,
        title: if extracted.title.is_empty() {
            resp.final_url.canonical()
        } else {
            extracted.title
        },
        description: extracted.description,
        headings: extracted.headings,
        body: extracted.body,
        links,
        content_hash,
        fetched_at,
        status: resp.status,
        depth: entry.depth,
        etag: resp.etag,
        last_modified: resp.last_modified,
    })
}

fn looks_like_binary(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    for ext in [
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".pdf", ".zip", ".tar", ".gz",
        ".xz", ".mp3", ".mp4", ".webm", ".woff", ".woff2", ".ttf", ".css", ".js", ".wasm", ".bin",
    ] {
        if lower.ends_with(ext) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lsh_matches_within_hamming_threshold() {
        let mut lsh = SimHashLsh::default();
        let base: u64 = 0x1234_5678_9abc_def0;
        lsh.insert(base);
        let near = base ^ (1 << 0) ^ (1 << 9) ^ (1 << 18) ^ (1 << 27) ^ (1 << 36) ^ (1 << 45);
        assert_eq!(hamming_distance(base, near), 6);
        assert!(lsh.contains_near_dup(near, SIMHASH_DUP_THRESHOLD));
        assert!(!lsh.contains_near_dup(!base, SIMHASH_DUP_THRESHOLD));
    }
}
