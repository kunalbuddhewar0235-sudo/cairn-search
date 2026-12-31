//! High-level Cairn search engine facade (v0.7.0):
//! Strict isolation between permanent crawled corpus and query-keyed live result cache,
//! WAL replay & compaction with provenance, query-conditioned Dory-2.0 ranker,
//! reliable live-fallback evaluation, diagnostics, backup & explicit repair.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::crawler::{self, CrawlConfig, CrawlReport, CrawledPage};
use crate::html::build_snippet;
use crate::index::{CandidateMatch, DocId, DocProvenance, Document, ParsedQuery, SearchIndex};
use crate::instant::{InstantAnswer, compute_instant_answer};
use crate::json::Json;
use crate::learning::{
    FEATURE_NAMES, FeedbackOutcome, LearningEngine, NUM_FEATURES, RankFeatures, unix_now,
};
use crate::live::{LiveSearchResult, live_keyword_search};
use crate::safety::inspect_url_safety;
use crate::storage::{FORMAT_VERSION, load_state, peek_state_version, save_state};
use crate::text::{fnv1a_64, unique_stems};
use crate::wal::{WalOp, append_wal, clear_wal, inspect_wal, read_wal, wal_size_bytes};

const MAX_RETRIEVAL_CACHE: usize = 256;
const MAX_QUERY_CACHE: usize = 256;
const MAX_LIVE_CACHE_QUERIES: usize = 128;
const MAX_LIVE_RESULTS_PER_QUERY: usize = 24;
const LIVE_CACHE_TTL_SECS: u64 = 1800; // 30 minutes
const WAL_AUTO_COMPACT_BYTES: u64 = 4 * 1024 * 1024;
const LIVE_DOC_ID_FLAG: u32 = 0x8000_0000;

/// Compute a deterministic, non-colliding transient DocId for a live URL.
pub fn live_doc_id(url: &str) -> DocId {
    LIVE_DOC_ID_FLAG | (fnv1a_64(url.as_bytes()) as u32 & 0x3FFF_FFFF)
}

/// Build a canonical, query-isolated cache key preserving operators, phrases, and exclusions.
pub fn normalized_query_cache_key(query: &str) -> String {
    let parsed = ParsedQuery::parse(query);
    normalized_query_cache_key_parsed(&parsed)
}

pub fn normalized_query_cache_key_parsed(parsed: &ParsedQuery) -> String {
    let mut pos: Vec<&str> = parsed.positive_stems.iter().map(String::as_str).collect();
    pos.sort_unstable();
    let mut neg: Vec<&str> = parsed.excluded_stems.iter().map(String::as_str).collect();
    neg.sort_unstable();
    let mut phrases: Vec<String> = parsed.phrases.iter().map(|p| p.join(" ")).collect();
    phrases.sort_unstable();
    let mut sites: Vec<&str> = parsed.site_filters.iter().map(String::as_str).collect();
    sites.sort_unstable();
    let mut inurl: Vec<&str> = parsed.inurl_filters.iter().map(String::as_str).collect();
    inurl.sort_unstable();
    let mut intitle: Vec<&str> = parsed.intitle_filters.iter().map(String::as_str).collect();
    intitle.sort_unstable();
    let mut fts: Vec<&str> = parsed.filetype_filters.iter().map(String::as_str).collect();
    fts.sort_unstable();
    let mut pfx: Vec<&str> = parsed.prefix_terms.iter().map(String::as_str).collect();
    pfx.sort_unstable();
    format!(
        "p=[{}]|n=[{}]|ph=[{}]|s=[{}]|u=[{}]|t=[{}]|f=[{}]|x=[{}]",
        pos.join(","),
        neg.join(","),
        phrases.join(";"),
        sites.join(","),
        inurl.join(","),
        intitle.join(","),
        fts.join(","),
        pfx.join(","),
    )
}

/// Temporary query-scoped live search hit kept strictly out of the permanent BM25F index.
#[derive(Debug, Clone)]
pub struct CachedLiveHit {
    pub doc_id: DocId,
    pub url: String,
    pub title: String,
    pub snippet: String,
    pub source: String,
    pub key_stems: Vec<String>,
    pub fetched_at: u64,
}

#[derive(Debug, Clone)]
struct LiveCacheEntry {
    cached_at: u64,
    hits: Vec<CachedLiveHit>,
}

/// Bounded, TTL-expiring, query-keyed live result cache preventing cross-query contamination.
#[derive(Debug, Default, Clone)]
pub struct LiveResultCache {
    entries: HashMap<String, LiveCacheEntry>,
    pub ttl_secs: u64,
    pub max_queries: usize,
}

impl LiveResultCache {
    pub fn new(max_queries: usize, ttl_secs: u64) -> Self {
        Self {
            entries: HashMap::new(),
            ttl_secs,
            max_queries: max_queries.max(4),
        }
    }

    pub fn insert(
        &mut self,
        query: &str,
        results: &[LiveSearchResult],
        now: u64,
    ) -> Vec<CachedLiveHit> {
        let key = normalized_query_cache_key(query);
        self.evict_expired(now);
        if !self.entries.contains_key(&key)
            && self.entries.len() >= self.max_queries
            && let Some(oldest_k) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.cached_at)
                .map(|(k, _)| k.clone())
        {
            self.entries.remove(&oldest_k);
        }
        let mut seen = HashSet::new();
        let mut hits = Vec::new();
        for item in results {
            if hits.len() >= MAX_LIVE_RESULTS_PER_QUERY {
                break;
            }
            if !inspect_url_safety(&item.url).safe_to_open {
                continue;
            }
            let canon = item.url.trim().trim_end_matches('/').to_ascii_lowercase();
            if !seen.insert(canon) {
                continue;
            }
            let combined = format!("{} {}", item.title, item.snippet);
            hits.push(CachedLiveHit {
                doc_id: live_doc_id(&item.url),
                url: item.url.clone(),
                title: item.title.clone(),
                snippet: item.snippet.clone(),
                source: item.source.to_string(),
                key_stems: unique_stems(&combined).into_iter().take(16).collect(),
                fetched_at: now,
            });
        }
        self.entries.insert(
            key,
            LiveCacheEntry {
                cached_at: now,
                hits: hits.clone(),
            },
        );
        hits
    }

    pub fn get(&mut self, query: &str, now: u64) -> Option<Vec<CachedLiveHit>> {
        let key = normalized_query_cache_key(query);
        self.evict_expired(now);
        self.entries.get(&key).map(|e| e.hits.clone())
    }

    pub fn key_stems_for(&self, doc_id: DocId) -> Option<Vec<String>> {
        for entry in self.entries.values() {
            if let Some(hit) = entry.hits.iter().find(|h| h.doc_id == doc_id) {
                return Some(hit.key_stems.clone());
            }
        }
        None
    }

    pub fn evict_expired(&mut self, now: u64) {
        let ttl = self.ttl_secs;
        self.entries
            .retain(|_, e| now.saturating_sub(e.cached_at) < ttl);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Live retrieval trigger assessment returned with every search response.
#[derive(Debug, Clone)]
pub struct LiveDecision {
    pub needs_live: bool,
    pub confidence: f64,
    pub strong_crawled_hits: usize,
    pub crawled_hits: usize,
    pub reason: &'static str,
}

/// Single ranked search hit with optional per-feature explanation and provenance.
#[derive(Debug, Clone)]
pub struct SearchHit {
    pub rank: usize,
    pub doc_id: DocId,
    pub url: String,
    pub title: String,
    pub snippet: String,
    pub score: f64,
    pub recurrent_delta: f64,
    pub learned: bool,
    pub pagerank: f64,
    pub features: RankFeatures,
    pub contributions: [f64; NUM_FEATURES],
    pub matched_terms: usize,
    pub expanded_hits: usize,
    pub original_terms_matched: Vec<String>,
    pub expanded_terms_matched: Vec<String>,
    pub query_coverage: f64,
    pub query_doc_ctr: f64,
    pub provenance: DocProvenance,
    pub is_live: bool,
    pub source: String,
}

/// Complete response from executing a search query.
#[derive(Debug, Clone)]
pub struct SearchResponse {
    pub query_id: u64,
    pub query: String,
    pub query_key: String,
    pub total_matches: usize,
    pub hits: Vec<SearchHit>,
    pub expanded_terms: Vec<(String, f64)>,
    pub spell_suggestions: Vec<(String, String)>,
    pub related_queries: Vec<String>,
    pub instant_answer: Option<InstantAnswer>,
    pub recurrent_loops: u8,
    pub adapted: bool,
    pub needs_live: bool,
    pub confidence: f64,
}

/// Instant suggestion bundle returned as the user types.
#[derive(Debug, Clone, Default)]
pub struct SuggestResponse {
    pub instant_answer: Option<InstantAnswer>,
    pub suggestions: Vec<String>,
}

/// Non-destructive diagnostic snapshot describing corpus provenance, WAL & learning health.
#[derive(Debug, Clone)]
pub struct DiagnosticReport {
    pub snapshot_version: Option<u32>,
    pub latest_version: u32,
    pub total_docs: usize,
    pub crawled_docs: usize,
    pub legacy_unknown_docs: usize,
    pub live_snapshot_docs: usize,
    pub suspect_short_legacy_docs: usize,
    pub wal_records: usize,
    pub wal_bytes: u64,
    pub wal_has_corrupt_tail: bool,
    pub live_cache_queries: usize,
    pub term_associations: usize,
    pub reformulations: usize,
    pub linear_weights_healthy: bool,
    pub recurrent_weights_healthy: bool,
}

/// Summary of an explicit backup + repair/rebuild operation.
#[derive(Debug, Clone)]
pub struct RepairReport {
    pub backup_path: Option<PathBuf>,
    pub removed_legacy: usize,
    pub removed_live_snapshots: usize,
    pub remaining_docs: usize,
    pub learning_reset: bool,
}

/// Main Cairn engine combining the permanent crawled index, isolated live cache, online learner, and WAL.
pub struct CairnEngine {
    pub index: SearchIndex,
    pub learner: LearningEngine,
    pub state_path: Option<PathBuf>,
    pub live_cache: LiveResultCache,
    retrieval_cache: HashMap<String, Arc<Vec<CandidateMatch>>>,
    query_cache: HashMap<String, Arc<(ParsedQuery, String, String)>>,
}

impl Default for CairnEngine {
    fn default() -> Self {
        Self::new(None)
    }
}

impl CairnEngine {
    pub fn new(state_path: Option<PathBuf>) -> Self {
        Self {
            index: SearchIndex::new(),
            learner: LearningEngine::new(),
            state_path,
            live_cache: LiveResultCache::new(MAX_LIVE_CACHE_QUERIES, LIVE_CACHE_TTL_SECS),
            retrieval_cache: HashMap::new(),
            query_cache: HashMap::new(),
        }
    }

    /// Open an engine backed by `state_path`, loading the base snapshot and replaying any `.wal`.
    pub fn open(state_path: impl AsRef<Path>) -> Result<Self, String> {
        let path = state_path.as_ref().to_path_buf();
        let (mut index, mut learner) = if path.exists() {
            load_state(&path)?
        } else {
            (SearchIndex::new(), LearningEngine::new())
        };

        // Replay durable WAL mutations appended since the last snapshot compaction.
        let ops = read_wal(&path);
        let mut docs_dirty = false;
        for op in ops {
            match op {
                WalOp::UpsertDoc {
                    url,
                    title,
                    description,
                    headings,
                    body,
                    fetched_at,
                    depth,
                } => {
                    let page = CrawledPage {
                        url,
                        title,
                        description,
                        headings,
                        content_hash: fnv1a_64(body.as_bytes()),
                        body,
                        links: Vec::new(),
                        fetched_at,
                        status: 200,
                        depth: depth.into(),
                        etag: None,
                        last_modified: None,
                    };
                    // Legacy UpsertDoc records had no provenance; mark honestly as LegacyUnknown.
                    index.upsert_page_with_provenance(&page, DocProvenance::LegacyUnknown);
                    docs_dirty = true;
                }
                WalOp::UpsertDocV2 {
                    url,
                    title,
                    description,
                    headings,
                    body,
                    fetched_at,
                    depth,
                    provenance,
                } => {
                    let page = CrawledPage {
                        url,
                        title,
                        description,
                        headings,
                        content_hash: fnv1a_64(body.as_bytes()),
                        body,
                        links: Vec::new(),
                        fetched_at,
                        status: 200,
                        depth: depth.into(),
                        etag: None,
                        last_modified: None,
                    };
                    index.upsert_page_with_provenance(&page, DocProvenance::from_u8(provenance));
                    docs_dirty = true;
                }
                WalOp::Click {
                    query_id,
                    doc_id,
                    dwell_secs,
                } => {
                    if docs_dirty {
                        index.finalize_incremental();
                        docs_dirty = false;
                    }
                    let keys = index
                        .doc_key_stems
                        .get(&doc_id)
                        .cloned()
                        .unwrap_or_default();
                    let _ = learner.record_click(query_id, doc_id, dwell_secs, &keys);
                }
                WalOp::Rate {
                    query_id,
                    doc_id,
                    rating,
                } => {
                    if docs_dirty {
                        index.finalize_incremental();
                        docs_dirty = false;
                    }
                    let keys = index
                        .doc_key_stems
                        .get(&doc_id)
                        .cloned()
                        .unwrap_or_default();
                    if index.docs.contains_key(&doc_id) || (doc_id & LIVE_DOC_ID_FLAG) != 0 {
                        let _ = learner.record_rating(query_id, doc_id, rating, &keys);
                    }
                }
                WalOp::ResetLearning => learner.reset(),
            }
        }
        if docs_dirty {
            index.finalize_incremental();
        } else {
            index.refresh_max_pr();
        }
        let _ = learner.validate_or_rollback_weights();

        Ok(Self {
            index,
            learner,
            state_path: Some(path),
            live_cache: LiveResultCache::new(MAX_LIVE_CACHE_QUERIES, LIVE_CACHE_TTL_SECS),
            retrieval_cache: HashMap::new(),
            query_cache: HashMap::new(),
        })
    }

    /// Persist full binary snapshot atomically (backing up older schema versions) and clear WAL.
    pub fn save(&self) -> Result<(), String> {
        match &self.state_path {
            Some(path) => {
                save_state(path, &self.index, &self.learner)?;
                let _ = clear_wal(path);
                Ok(())
            }
            None => Ok(()),
        }
    }

    /// Explicitly compact the append-only WAL into the base snapshot file.
    pub fn compact(&self) -> Result<u64, String> {
        let Some(path) = &self.state_path else {
            return Ok(0);
        };
        let reclaimed = wal_size_bytes(path);
        save_state(path, &self.index, &self.learner)?;
        clear_wal(path)?;
        Ok(reclaimed)
    }

    /// Current companion WAL byte size on disk.
    pub fn wal_bytes(&self) -> u64 {
        self.state_path.as_deref().map(wal_size_bytes).unwrap_or(0)
    }

    /// Snapshot adaptive priorities and conditional-GET validators so crawling can run without holding a lock.
    pub fn prepare_crawl(&self) -> (HashMap<String, f64>, crawler::UrlValidators) {
        let doc_urls: HashMap<DocId, String> = self
            .index
            .docs
            .iter()
            .map(|(&id, doc)| (id, doc.url.clone()))
            .collect();
        (
            self.learner.crawl_priorities(&doc_urls),
            self.index.url_validators(),
        )
    }

    /// Merge verified crawled pages into the permanent index, preserving existing anchors.
    pub fn apply_crawl_report(&mut self, report: &CrawlReport) {
        if report.pages.is_empty() {
            return;
        }
        let mut seen_anchors: HashSet<(String, String)> = HashSet::new();
        let mut all_anchors: Vec<(String, String)> = Vec::new();
        for doc in self.index.docs.values() {
            for a in &doc.incoming_anchors {
                let pair = (doc.url.clone(), a.clone());
                if seen_anchors.insert(pair.clone()) {
                    all_anchors.push(pair);
                }
            }
        }
        for page in &report.pages {
            self.index
                .upsert_page_with_provenance(page, DocProvenance::Crawled);
            for link in &page.links {
                if !link.nofollow && !link.anchor_text.trim().is_empty() {
                    let pair = (link.url.clone(), link.anchor_text.clone());
                    if seen_anchors.insert(pair.clone()) {
                        all_anchors.push(pair);
                    }
                }
            }
        }
        self.index.finalize_graph(&all_anchors);
        self.retrieval_cache.clear();
    }

    /// Crawl `seeds` using adaptive priorities, sitemaps, and conditional-GET validators.
    pub fn crawl(&mut self, seeds: &[String], config: &CrawlConfig) -> CrawlReport {
        let (priorities, validators) = self.prepare_crawl();
        let report = crawler::crawl_with_validators(seeds, config, &priorities, &validators);
        self.apply_crawl_report(&report);
        report
    }

    /// Assess whether local crawled results confidently answer `query` or live search is needed.
    pub fn evaluate_live_need(&self, query: &str, resp: &SearchResponse) -> LiveDecision {
        let parsed = ParsedQuery::parse(query);
        self.evaluate_live_need_parsed(&parsed, resp)
    }

    pub fn evaluate_live_need_parsed(
        &self,
        parsed: &ParsedQuery,
        resp: &SearchResponse,
    ) -> LiveDecision {
        if resp.instant_answer.is_some()
            || parsed.has_filters_only()
            || parsed.positive_stems.is_empty()
        {
            return LiveDecision {
                needs_live: false,
                confidence: 1.0,
                strong_crawled_hits: resp.hits.len(),
                crawled_hits: resp.hits.len(),
                reason: "instant_or_filter_query",
            };
        }
        let n_stems = parsed.positive_stems.len();
        let min_rel = match n_stems {
            1 => 0.35,
            2 => 0.45,
            _ => 0.50,
        };
        let required_terms = if n_stems >= 4 {
            (n_stems * 3).div_ceil(4)
        } else {
            n_stems
        };
        let crawled_hits = resp
            .hits
            .iter()
            .filter(|h| !h.is_live && h.provenance == DocProvenance::Crawled)
            .count();
        let strong_crawled = resp
            .hits
            .iter()
            .filter(|h| {
                !h.is_live
                    && h.provenance == DocProvenance::Crawled
                    && h.matched_terms >= required_terms
                    && h.features.0[0] >= min_rel
            })
            .count();
        let confidence = ((strong_crawled as f64 / 3.0) * 0.65
            + (crawled_hits as f64 / 6.0) * 0.35)
            .clamp(0.0, 1.0);
        if strong_crawled >= 2 && crawled_hits >= 5 {
            LiveDecision {
                needs_live: false,
                confidence,
                strong_crawled_hits: strong_crawled,
                crawled_hits,
                reason: "sufficient_verified_crawled_corpus",
            }
        } else if crawled_hits == 0 {
            LiveDecision {
                needs_live: true,
                confidence: 0.0,
                strong_crawled_hits: 0,
                crawled_hits: 0,
                reason: "no_verified_crawled_matches",
            }
        } else {
            LiveDecision {
                needs_live: true,
                confidence,
                strong_crawled_hits: strong_crawled,
                crawled_hits,
                reason: "sparse_or_partial_crawled_matches",
            }
        }
    }

    /// Execute a search combining verified corpus hits with any fresh, exact-query-keyed live cache hits.
    pub fn search(&mut self, query: &str, limit: usize, adapt: bool) -> SearchResponse {
        self.search_internal(query, limit, adapt, None, None, None)
    }

    /// Cache live hits strictly under `query`'s normalized signature (NEVER inserts into main index)
    /// and immediately return ranked combined results reusing `existing_query_id` when supplied.
    pub fn apply_live_results_for_query(
        &mut self,
        existing_query_id: Option<u64>,
        query: &str,
        live_results: &[LiveSearchResult],
        limit: usize,
        adapt: bool,
    ) -> SearchResponse {
        let now = unix_now();
        let cached = self.live_cache.insert(query, live_results, now);
        self.search_internal(query, limit, adapt, Some(cached), existing_query_id, None)
    }

    /// Cache live hits under `query`'s normalized signature and merge live autocomplete
    /// suggestions (Google Suggest / DuckDuckGo AC) into `SearchResponse::related_queries`.
    pub fn apply_live_bundle_for_query(
        &mut self,
        existing_query_id: Option<u64>,
        query: &str,
        live_results: &[LiveSearchResult],
        live_suggestions: &[String],
        limit: usize,
        adapt: bool,
    ) -> SearchResponse {
        let now = unix_now();
        let cached = self.live_cache.insert(query, live_results, now);
        self.search_internal(
            query,
            limit,
            adapt,
            Some(cached),
            existing_query_id,
            Some(live_suggestions),
        )
    }

    /// Cache live results strictly in the bounded query-keyed live cache without polluting BM25F.
    pub fn cache_live_results(&mut self, query: &str, live_results: &[LiveSearchResult]) -> usize {
        self.live_cache
            .insert(query, live_results, unix_now())
            .len()
    }

    fn search_internal(
        &mut self,
        query: &str,
        limit: usize,
        adapt: bool,
        live_override: Option<Vec<CachedLiveHit>>,
        reuse_query_id: Option<u64>,
        extra_suggestions: Option<&[String]>,
    ) -> SearchResponse {
        let trimmed = query.trim();
        let instant_answer = compute_instant_answer(trimmed);
        let q_analysis = if let Some(cached) = self.query_cache.get(trimmed) {
            Arc::clone(cached)
        } else {
            let parsed = ParsedQuery::parse(trimmed);
            let qkey = normalized_query_cache_key_parsed(&parsed);
            let qsig = if parsed.positive_stems.is_empty() {
                String::new()
            } else {
                let mut sorted: Vec<&str> =
                    parsed.positive_stems.iter().map(String::as_str).collect();
                sorted.sort_unstable();
                sorted.join(" ")
            };
            let entry = Arc::new((parsed, qkey, qsig));
            if self.query_cache.len() >= MAX_QUERY_CACHE {
                self.query_cache.clear();
            }
            self.query_cache
                .insert(trimmed.to_string(), Arc::clone(&entry));
            entry
        };
        let parsed_q = &q_analysis.0;
        let query_key = q_analysis.1.clone();
        let sig = q_analysis.2.as_str();
        let q_stems = &parsed_q.positive_stems;
        let now = unix_now();

        let expanded_terms = if adapt && !q_stems.is_empty() {
            self.learner.expanded_terms(sig, 5)
        } else {
            Vec::new()
        };

        let cache_key = if expanded_terms.is_empty() {
            query_key.clone()
        } else {
            let mut key = String::with_capacity(query_key.len() + expanded_terms.len() * 14);
            key.push_str(&query_key);
            key.push('|');
            for (t, w) in &expanded_terms {
                key.push_str(t);
                key.push(':');
                key.push_str(&((*w * 100.0) as i32).to_string());
                key.push(',');
            }
            key
        };
        let candidates: Arc<Vec<CandidateMatch>> =
            if let Some(cached) = self.retrieval_cache.get(&cache_key) {
                Arc::clone(cached)
            } else {
                let computed = Arc::new(
                    self.index
                        .retrieve_candidates_parsed(parsed_q, &expanded_terms),
                );
                if self.retrieval_cache.len() >= MAX_RETRIEVAL_CACHE {
                    self.retrieval_cache.clear();
                }
                self.retrieval_cache
                    .insert(cache_key, Arc::clone(&computed));
                computed
            };

        let weights = if adapt {
            self.learner.weights
        } else {
            self.learner.initial_weights
        };
        let loops = self.learner.recurrent.loop_count;

        #[allow(clippy::type_complexity)]
        let mut scored: Vec<(
            f64,
            f64,
            RankFeatures,
            [f64; NUM_FEATURES],
            Option<usize>,
            Option<(CandidateMatch, CachedLiveHit)>,
        )> = Vec::with_capacity(candidates.len() + 16);

        let mut seen_urls: HashSet<String> = HashSet::with_capacity(candidates.len());
        for (cand_idx, cand) in candidates.iter().enumerate() {
            let Some(doc) = self.index.docs.get(&cand.doc_id) else {
                continue;
            };
            let key_stems = self
                .index
                .doc_key_stems
                .get(&cand.doc_id)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            let (ctr, global_q, dwell_q, recency, semantic, explore) = if adapt {
                self.learner.learned_features(
                    sig,
                    q_stems,
                    cand.doc_id,
                    key_stems,
                    doc.fetched_at,
                    now,
                )
            } else {
                let age_days = now.saturating_sub(doc.fetched_at) as f64 / 86_400.0;
                (0.12, 0.0, 0.0, (-age_days / 45.0).exp(), 0.0, 0.0)
            };

            let features = RankFeatures([
                cand.bm25f,
                cand.phrase_proximity,
                cand.title_coverage,
                cand.anchor_match,
                cand.pagerank_norm,
                ctr,
                global_q,
                dwell_q,
                recency,
                semantic,
                cand.url_depth_score,
                explore,
            ]);
            let mut contributions = [0.0; NUM_FEATURES];
            let mut total_score = 0.0;
            for i in 0..NUM_FEATURES {
                let c = features.0[i] * weights[i];
                contributions[i] = c;
                total_score += c;
            }
            let rec_delta = if adapt {
                self.learner
                    .recurrent
                    .forward_conditioned(&features.0, loops, cand.query_coverage)
                    .0
            } else {
                0.0
            };
            total_score += rec_delta;
            seen_urls.insert(doc.url.trim().trim_end_matches('/').to_ascii_lowercase());
            scored.push((
                total_score,
                rec_delta,
                features,
                contributions,
                Some(cand_idx),
                None,
            ));
        }

        // Merge ONLY temporary live hits belonging to THIS exact normalized query key.
        let active_live = live_override.or_else(|| self.live_cache.get(trimmed, now));
        let has_live_results = active_live.as_ref().is_some_and(|v| !v.is_empty());
        if let Some(live_hits) = active_live {
            let q_len = q_stems.len().max(1) as f64;
            for (rank_idx, lh) in live_hits.into_iter().enumerate() {
                let canon = lh.url.trim().trim_end_matches('/').to_ascii_lowercase();
                if seen_urls.contains(&canon) {
                    continue;
                }
                let title_stems = unique_stems(&lh.title);
                let body_stems = unique_stems(&format!("{} {}", lh.title, lh.snippet));
                let orig_matched: Vec<String> = q_stems
                    .iter()
                    .filter(|s| body_stems.contains(*s))
                    .cloned()
                    .collect();
                if !q_stems.is_empty() && orig_matched.is_empty() {
                    continue;
                }
                if parsed_q
                    .excluded_stems
                    .iter()
                    .any(|neg| body_stems.contains(neg))
                {
                    continue;
                }
                let title_hits = q_stems.iter().filter(|s| title_stems.contains(*s)).count();
                let cov = (orig_matched.len() as f64 / q_len).clamp(0.0, 1.0);
                let title_cov = (title_hits as f64 / q_len).clamp(0.0, 1.0);
                let source_bonus = match lh.source.as_str() {
                    "wikipedia" | "mdn" | "ddg_instant" => 0.14,
                    "bing" | "ddg" | "ddg_lite" | "mojeek" => 0.10,
                    _ => 0.06,
                };
                let rank_decay = 1.0 / (1.0 + rank_idx as f64 * 0.12);
                let bm25_est = (0.45 * cov + 0.30 * title_cov + 0.15 * rank_decay + source_bonus)
                    .clamp(0.05, 0.96);
                let (ctr, global_q, dwell_q, recency, semantic, explore) = if adapt {
                    self.learner.learned_features(
                        sig,
                        q_stems,
                        lh.doc_id,
                        &lh.key_stems,
                        lh.fetched_at,
                        now,
                    )
                } else {
                    (0.12, 0.0, 0.0, 1.0, 0.0, 0.0)
                };
                let features = RankFeatures([
                    bm25_est,
                    0.35 * cov,
                    title_cov,
                    0.0,
                    0.5 * rank_decay,
                    ctr,
                    global_q,
                    dwell_q,
                    recency,
                    semantic,
                    0.5,
                    explore,
                ]);
                let mut contributions = [0.0; NUM_FEATURES];
                let mut total_score = 0.0;
                for i in 0..NUM_FEATURES {
                    let c = features.0[i] * weights[i];
                    contributions[i] = c;
                    total_score += c;
                }
                let rec_delta = if adapt {
                    self.learner
                        .recurrent
                        .forward_conditioned(&features.0, loops, cov)
                        .0
                } else {
                    0.0
                };
                total_score += rec_delta;
                seen_urls.insert(canon);
                let cand = CandidateMatch {
                    doc_id: lh.doc_id,
                    bm25f: bm25_est,
                    original_bm25f: bm25_est,
                    expansion_bm25f: 0.0,
                    phrase_proximity: 0.35 * cov,
                    title_coverage: title_cov,
                    anchor_match: 0.0,
                    pagerank_norm: 0.5 * rank_decay,
                    url_depth_score: 0.5,
                    query_coverage: cov,
                    matched_terms: orig_matched.len(),
                    expanded_hits: 0,
                    original_terms_matched: orig_matched,
                    expanded_terms_matched: Vec::new(),
                };
                scored.push((
                    total_score,
                    rec_delta,
                    features,
                    contributions,
                    None,
                    Some((cand, lh)),
                ));
            }
        }

        let total_matches = scored.len();

        // Bounded elastic latent refinement pass (`k >= 2`): gated by original query coverage
        // using borrowed `&str` stems so zero concept strings are cloned.
        if adapt && loops >= 2 && scored.len() > 2 {
            let top_k = scored.len().min(3);
            scored.select_nth_unstable_by(top_k - 1, |a, b| b.0.total_cmp(&a.0));
            let mut concept_counts: HashMap<&str, usize> = HashMap::with_capacity(24);
            for item in scored.iter().take(top_k) {
                let (doc_id, cov) = if let Some(ci) = item.4 {
                    (candidates[ci].doc_id, candidates[ci].query_coverage)
                } else if let Some((c, _)) = &item.5 {
                    (c.doc_id, c.query_coverage)
                } else {
                    continue;
                };
                if cov < 0.5 {
                    continue;
                }
                let ks = item
                    .5
                    .as_ref()
                    .map(|(_, l)| l.key_stems.as_slice())
                    .or_else(|| self.index.doc_key_stems.get(&doc_id).map(Vec::as_slice));
                if let Some(stems) = ks {
                    for s in stems.iter().take(8) {
                        if !q_stems.iter().any(|qs| qs == s) {
                            *concept_counts.entry(s.as_str()).or_insert(0) += 1;
                        }
                    }
                }
            }
            let centroid: Vec<String> = concept_counts
                .into_iter()
                .filter(|(_, c)| *c >= 2)
                .map(|(s, _)| s.to_string())
                .take(4)
                .collect();
            if !centroid.is_empty() {
                let loop_gain = (0.03 * (loops.saturating_sub(1) as f64)).min(0.10);
                let inv_c = 1.0 / centroid.len() as f64;
                for item in &mut scored {
                    let (doc_id, cov) = if let Some(ci) = item.4 {
                        (candidates[ci].doc_id, candidates[ci].query_coverage)
                    } else if let Some((c, _)) = &item.5 {
                        (c.doc_id, c.query_coverage)
                    } else {
                        continue;
                    };
                    let ks = item
                        .5
                        .as_ref()
                        .map(|(_, l)| l.key_stems.as_slice())
                        .or_else(|| self.index.doc_key_stems.get(&doc_id).map(Vec::as_slice));
                    if let Some(stems) = ks {
                        let overlap = centroid
                            .iter()
                            .filter(|c| stems.iter().any(|s| s == *c))
                            .count();
                        if overlap > 0 {
                            let boost = (loop_gain * (overlap as f64 * inv_c) * cov).min(0.12);
                            item.0 += boost;
                            item.1 += boost;
                        }
                    }
                }
            }
        }

        let top_n = limit.clamp(1, 100);
        if scored.len() > top_n {
            scored.select_nth_unstable_by(top_n, |a, b| b.0.total_cmp(&a.0));
            scored.truncate(top_n);
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));

        let displayed_for_log: Vec<(DocId, RankFeatures)> = scored
            .iter()
            .filter_map(|(_, _, feat, _, cand_idx_opt, live_opt)| {
                let did = if let Some(ci) = cand_idx_opt {
                    candidates[*ci].doc_id
                } else {
                    live_opt.as_ref()?.0.doc_id
                };
                Some((did, *feat))
            })
            .collect();

        let query_id = if adapt && !q_stems.is_empty() {
            if let Some(existing_qid) = reuse_query_id.filter(|&id| id > 0) {
                self.learner
                    .update_displayed_snapshot(existing_qid, displayed_for_log);
                existing_qid
            } else {
                self.learner.record_search(trimmed, displayed_for_log)
            }
        } else {
            0
        };

        let mut hits = Vec::with_capacity(scored.len());
        for (idx, (score, recurrent_delta, features, contributions, cand_idx_opt, live_meta)) in
            scored.into_iter().enumerate()
        {
            if let Some((cand, lh)) = live_meta {
                let learned = self
                    .learner
                    .query_doc_stats
                    .get(sig)
                    .and_then(|m| m.get(&cand.doc_id))
                    .is_some_and(|st| st.clicks > 0.01 || st.positive_votes > 0.01);
                hits.push(SearchHit {
                    rank: idx + 1,
                    doc_id: cand.doc_id,
                    url: lh.url,
                    title: lh.title,
                    snippet: lh.snippet,
                    score,
                    recurrent_delta,
                    learned,
                    pagerank: 0.0,
                    features,
                    contributions,
                    matched_terms: cand.matched_terms,
                    expanded_hits: cand.expanded_hits,
                    original_terms_matched: cand.original_terms_matched,
                    expanded_terms_matched: cand.expanded_terms_matched,
                    query_coverage: cand.query_coverage,
                    query_doc_ctr: features.0[5],
                    provenance: DocProvenance::LiveSnapshot,
                    is_live: true,
                    source: lh.source,
                });
            } else if let Some(ci) = cand_idx_opt {
                let cand = &candidates[ci];
                let learned = self
                    .learner
                    .query_doc_stats
                    .get(sig)
                    .and_then(|m| m.get(&cand.doc_id))
                    .is_some_and(|st| st.clicks > 0.01 || st.positive_votes > 0.01);
                if let Some(doc) = self.index.docs.get(&cand.doc_id) {
                    hits.push(SearchHit {
                        rank: idx + 1,
                        doc_id: cand.doc_id,
                        url: doc.url.clone(),
                        title: doc.title.clone(),
                        snippet: build_snippet(&doc.body, &doc.description, trimmed, 190),
                        score,
                        recurrent_delta,
                        learned,
                        pagerank: doc.pagerank,
                        features,
                        contributions,
                        matched_terms: cand.matched_terms,
                        expanded_hits: cand.expanded_hits,
                        original_terms_matched: cand.original_terms_matched.clone(),
                        expanded_terms_matched: cand.expanded_terms_matched.clone(),
                        query_coverage: cand.query_coverage,
                        query_doc_ctr: features.0[5],
                        provenance: doc.provenance,
                        is_live: false,
                        source: doc.provenance.as_str().to_string(),
                    });
                }
            }
        }

        let mut spell_suggestions = Vec::new();
        if hits.len() < 3 && instant_answer.is_none() {
            for raw_word in trimmed.split_whitespace() {
                if raw_word.starts_with('-') || raw_word.contains(':') || raw_word.ends_with('*') {
                    continue;
                }
                let clean: String = raw_word.chars().filter(|c| c.is_alphanumeric()).collect();
                if let Some(suggestion) = self.index.suggest_spelling(&clean) {
                    spell_suggestions.push((clean, suggestion));
                }
            }
        }

        let mut related_queries = self.learner.related_queries(trimmed, 4);
        if let Some(extra) = extra_suggestions {
            let qlow = trimmed.to_ascii_lowercase();
            for s in extra {
                let clean = s.trim();
                let slow = clean.to_ascii_lowercase();
                if !clean.is_empty()
                    && slow != qlow
                    && !related_queries
                        .iter()
                        .any(|r| r.eq_ignore_ascii_case(clean))
                    && related_queries.len() < 8
                {
                    related_queries.push(clean.to_string());
                }
            }
        }
        let expanded_terms_display: Vec<(String, f64)> = expanded_terms
            .iter()
            .map(|(stem, w)| (self.index.display_word(stem), *w))
            .collect();

        let mut resp = SearchResponse {
            query_id,
            query: trimmed.to_string(),
            query_key,
            total_matches,
            hits,
            expanded_terms: expanded_terms_display,
            spell_suggestions,
            related_queries,
            instant_answer,
            recurrent_loops: loops,
            adapted: adapt,
            needs_live: false,
            confidence: 0.0,
        };
        let decision = self.evaluate_live_need_parsed(parsed_q, &resp);
        resp.needs_live = if has_live_results {
            false
        } else {
            decision.needs_live
        };
        resp.confidence = if has_live_results {
            decision.confidence.max(0.75)
        } else {
            decision.confidence
        };
        resp
    }

    /// Sub-millisecond autocomplete & instant-answer suggestions as the user types.
    pub fn autocomplete(&self, prefix: &str, limit: usize) -> SuggestResponse {
        let trimmed = prefix.trim();
        let instant_answer = compute_instant_answer(trimmed);
        if trimmed.is_empty() || limit == 0 {
            return SuggestResponse {
                instant_answer,
                suggestions: Vec::new(),
            };
        }
        let low = trimmed.to_ascii_lowercase();
        let mut seen = HashSet::new();
        let mut out = Vec::new();

        for doc in self.index.docs.values() {
            if doc.title.to_ascii_lowercase().contains(&low) && seen.insert(doc.title.clone()) {
                out.push(doc.title.clone());
                if out.len() >= limit {
                    return SuggestResponse {
                        instant_answer,
                        suggestions: out,
                    };
                }
            }
        }
        for (_, to) in self.learner.reformulations.keys() {
            if to.to_ascii_lowercase().starts_with(&low) && seen.insert(to.clone()) {
                out.push(to.clone());
                if out.len() >= limit {
                    return SuggestResponse {
                        instant_answer,
                        suggestions: out,
                    };
                }
            }
        }
        let last_word = low.split_whitespace().next_back().unwrap_or(&low);
        let leading = low
            .rsplit_once(char::is_whitespace)
            .map(|(p, _)| format!("{p} "))
            .unwrap_or_default();
        for w in self.index.autocomplete_words(last_word, limit) {
            let candidate = format!("{leading}{w}");
            if seen.insert(candidate.clone()) {
                out.push(candidate);
                if out.len() >= limit {
                    break;
                }
            }
        }
        SuggestResponse {
            instant_answer,
            suggestions: out,
        }
    }

    pub fn serialize_snapshot(&self) -> Option<(PathBuf, Vec<u8>)> {
        self.state_path.as_ref().map(|p| {
            (
                p.clone(),
                crate::storage::serialize_state(&self.index, &self.learner),
            )
        })
    }

    /// Record click feedback and append to WAL in O(1) microseconds (works for both crawled & cached live hits).
    pub fn record_click(
        &mut self,
        query_id: u64,
        doc_id: DocId,
        dwell_secs: f64,
    ) -> Result<FeedbackOutcome, String> {
        let key_stems = self
            .index
            .doc_key_stems
            .get(&doc_id)
            .cloned()
            .or_else(|| self.live_cache.key_stems_for(doc_id))
            .unwrap_or_default();
        let out = self
            .learner
            .record_click(query_id, doc_id, dwell_secs, &key_stems)?;
        if !out.deduplicated {
            self.retrieval_cache.clear();
            if let Some(path) = self.state_path.clone() {
                let _ = append_wal(
                    &path,
                    &WalOp::Click {
                        query_id,
                        doc_id,
                        dwell_secs,
                    },
                );
                if wal_size_bytes(&path) >= WAL_AUTO_COMPACT_BYTES {
                    let _ = self.compact();
                }
            }
        }
        Ok(out)
    }

    pub fn record_click_by_rank(
        &mut self,
        query_id: u64,
        rank: usize,
        dwell_secs: f64,
    ) -> Result<FeedbackOutcome, String> {
        if rank == 0 {
            return Err("rank must be 1-based (>= 1)".to_string());
        }
        let doc_id = self
            .learner
            .recent_queries
            .iter()
            .find(|q| q.query_id == query_id)
            .and_then(|q| q.displayed.get(rank - 1))
            .map(|(id, _)| *id)
            .ok_or_else(|| format!("rank {rank} not found for query_id {query_id}"))?;
        self.record_click(query_id, doc_id, dwell_secs)
    }

    pub fn record_rating(
        &mut self,
        query_id: Option<u64>,
        doc_id: DocId,
        rating: i32,
    ) -> Result<FeedbackOutcome, String> {
        let in_live = self.live_cache.key_stems_for(doc_id);
        let in_recent = query_id.is_some_and(|qid| {
            self.learner
                .recent_queries
                .iter()
                .any(|q| q.query_id == qid && q.displayed.iter().any(|(d, _)| *d == doc_id))
        });
        if !self.index.docs.contains_key(&doc_id) && in_live.is_none() && !in_recent {
            return Err(format!("doc_id {doc_id} not found in index or live cache"));
        }
        let key_stems = self
            .index
            .doc_key_stems
            .get(&doc_id)
            .cloned()
            .or(in_live)
            .unwrap_or_default();
        let out = self
            .learner
            .record_rating(query_id, doc_id, rating, &key_stems);
        self.retrieval_cache.clear();
        if let Some(path) = self.state_path.clone() {
            let _ = append_wal(
                &path,
                &WalOp::Rate {
                    query_id,
                    doc_id,
                    rating,
                },
            );
            if wal_size_bytes(&path) >= WAL_AUTO_COMPACT_BYTES {
                let _ = self.compact();
            }
        }
        Ok(out)
    }

    pub fn reset_learning(&mut self) {
        self.learner.reset();
        self.retrieval_cache.clear();
        if let Some(path) = &self.state_path {
            let _ = append_wal(path, &WalOp::ResetLearning);
        }
    }

    pub fn recurrent_loops(&self) -> u8 {
        self.learner.recurrent.loop_count
    }

    pub fn set_recurrent_loops(&mut self, k: u8) {
        self.learner.recurrent.set_loops(k);
        self.retrieval_cache.clear();
    }

    /// Legacy permanent snapshot helper: tags inserted entries explicitly as `DocProvenance::LiveSnapshot`
    /// and writes `UpsertDocV2`. Default live searches MUST use `cache_live_results` /
    /// `apply_live_results_for_query` instead so temporary SERP hits never pollute the BM25F corpus.
    pub fn ingest_live_results(&mut self, results: &[LiveSearchResult]) -> usize {
        if results.is_empty() {
            return 0;
        }
        let mut added = 0usize;
        let now = unix_now();
        for item in results {
            if !inspect_url_safety(&item.url).safe_to_open {
                continue;
            }
            if let Some(&existing_id) = self.index.url_to_id.get(&item.url)
                && self
                    .index
                    .docs
                    .get(&existing_id)
                    .is_some_and(|d| d.body.len() >= 350)
            {
                continue;
            }
            let body = if item.snippet.is_empty() {
                item.title.clone()
            } else {
                format!("{}. {}", item.title, item.snippet)
            };
            let page = CrawledPage {
                url: item.url.clone(),
                title: item.title.clone(),
                description: item.snippet.clone(),
                headings: item.title.clone(),
                content_hash: fnv1a_64(body.as_bytes()),
                body,
                links: Vec::new(),
                fetched_at: now,
                status: 200,
                depth: 1,
                etag: None,
                last_modified: None,
            };
            self.index
                .upsert_page_with_provenance(&page, DocProvenance::LiveSnapshot);
            if let Some(path) = &self.state_path {
                let _ = append_wal(
                    path,
                    &WalOp::UpsertDocV2 {
                        url: page.url,
                        title: page.title,
                        description: page.description,
                        headings: page.headings,
                        body: page.body,
                        fetched_at: page.fetched_at,
                        depth: page.depth.min(u8::MAX as usize) as u8,
                        provenance: DocProvenance::LiveSnapshot.as_u8(),
                    },
                );
            }
            added += 1;
        }
        if added > 0 {
            self.index.finalize_incremental();
            self.retrieval_cache.clear();
            if let Some(path) = self.state_path.clone()
                && wal_size_bytes(&path) >= WAL_AUTO_COMPACT_BYTES
            {
                let _ = self.compact();
            }
        }
        added
    }

    /// Query live public web search sources and store them strictly in the isolated query-keyed live cache.
    pub fn live_search_and_learn(&mut self, query: &str, limit: usize) -> usize {
        let hits = live_keyword_search(query, limit);
        self.cache_live_results(query, &hits)
    }

    /// Non-destructive diagnostic inspecting provenance, legacy contamination signs, WAL, and learning health.
    pub fn diagnose(&self) -> DiagnosticReport {
        let snapshot_version = self
            .state_path
            .as_deref()
            .and_then(|p| peek_state_version(p).ok());
        let (wal_records, wal_bytes, wal_has_corrupt_tail) = self
            .state_path
            .as_deref()
            .map(inspect_wal)
            .unwrap_or((0, 0, false));
        let mut crawled_docs = 0usize;
        let mut legacy_unknown_docs = 0usize;
        let mut live_snapshot_docs = 0usize;
        let mut suspect_short_legacy_docs = 0usize;
        for doc in self.index.docs.values() {
            match doc.provenance {
                DocProvenance::Crawled => crawled_docs += 1,
                DocProvenance::LegacyUnknown => {
                    legacy_unknown_docs += 1;
                    if doc.body.len() < 360
                        && doc.outgoing_urls.is_empty()
                        && doc.incoming_anchors.is_empty()
                    {
                        suspect_short_legacy_docs += 1;
                    }
                }
                DocProvenance::LiveSnapshot => live_snapshot_docs += 1,
            }
        }
        let linear_weights_healthy = self
            .learner
            .weights
            .iter()
            .all(|w| w.is_finite() && w.abs() <= 10.0)
            && self.learner.weights[0] >= 1.0;

        DiagnosticReport {
            snapshot_version,
            latest_version: FORMAT_VERSION,
            total_docs: self.index.docs.len(),
            crawled_docs,
            legacy_unknown_docs,
            live_snapshot_docs,
            suspect_short_legacy_docs,
            wal_records,
            wal_bytes,
            wal_has_corrupt_tail,
            live_cache_queries: self.live_cache.len(),
            term_associations: self
                .learner
                .term_associations
                .values()
                .map(HashMap::len)
                .sum(),
            reformulations: self.learner.reformulations.len(),
            linear_weights_healthy,
            recurrent_weights_healthy: self.learner.recurrent.is_healthy(),
        }
    }

    /// Explicit backup + repair/rebuild command. Never runs destructively without caller flags.
    pub fn repair_index(
        &mut self,
        drop_legacy: bool,
        drop_live_snapshots: bool,
        reset_learning: bool,
    ) -> Result<RepairReport, String> {
        let backup_path = if let Some(path) = &self.state_path
            && path.exists()
        {
            let mut bak_name = path.as_os_str().to_os_string();
            bak_name.push(format!(".repair-{}.bak", unix_now()));
            let bak = PathBuf::from(bak_name);
            fs::copy(path, &bak).map_err(|e| format!("backup failed: {e}"))?;
            Some(bak)
        } else {
            None
        };

        let to_remove: Vec<(DocId, DocProvenance)> = self
            .index
            .docs
            .iter()
            .filter_map(|(&id, doc)| match doc.provenance {
                DocProvenance::LegacyUnknown if drop_legacy => Some((id, doc.provenance)),
                DocProvenance::LiveSnapshot if drop_live_snapshots => Some((id, doc.provenance)),
                _ => None,
            })
            .collect();

        let mut removed_legacy = 0usize;
        let mut removed_live_snapshots = 0usize;
        for (id, prov) in to_remove {
            if self.index.remove_doc(id) {
                match prov {
                    DocProvenance::LegacyUnknown => removed_legacy += 1,
                    DocProvenance::LiveSnapshot => removed_live_snapshots += 1,
                    DocProvenance::Crawled => {}
                }
            }
        }
        self.index.rebuild_all();
        self.retrieval_cache.clear();
        self.live_cache.clear();

        if reset_learning {
            self.learner.reset();
        }
        if self.state_path.is_some() {
            self.save()?;
        }

        Ok(RepairReport {
            backup_path,
            removed_legacy,
            removed_live_snapshots,
            remaining_docs: self.index.docs.len(),
            learning_reset: reset_learning,
        })
    }

    pub fn document(&self, doc_id: DocId) -> Option<&Document> {
        self.index.docs.get(&doc_id)
    }

    pub fn stats_json(&self) -> Json {
        let diag = self.diagnose();
        let mut root = Json::object();
        root.insert(
            "version",
            Json::String(env!("CARGO_PKG_VERSION").to_string()),
        );
        root.insert("documents", Json::Number(self.index.doc_count() as f64));
        root.insert("crawled_docs", Json::Number(diag.crawled_docs as f64));
        root.insert(
            "legacy_unknown_docs",
            Json::Number(diag.legacy_unknown_docs as f64),
        );
        root.insert(
            "live_snapshot_docs",
            Json::Number(diag.live_snapshot_docs as f64),
        );
        root.insert(
            "live_cache_queries",
            Json::Number(diag.live_cache_queries as f64),
        );
        root.insert("unique_terms", Json::Number(self.index.term_count() as f64));
        root.insert(
            "vocabulary_size",
            Json::Number(self.index.vocab.len() as f64),
        );
        root.insert("wal_bytes", Json::Number(self.wal_bytes() as f64));
        root.insert("tls_backend", Json::String(tls_backend_name().to_string()));
        root.insert(
            "recurrent_loops",
            Json::Number(self.learner.recurrent.loop_count as f64),
        );
        root.insert(
            "recurrent_updates",
            Json::Number(self.learner.recurrent.updates as f64),
        );
        root.insert(
            "recurrent_healthy",
            Json::Bool(diag.recurrent_weights_healthy),
        );
        root.insert(
            "total_searches",
            Json::Number(self.learner.total_searches as f64),
        );
        root.insert(
            "total_clicks",
            Json::Number(self.learner.total_clicks as f64),
        );
        root.insert(
            "total_ratings",
            Json::Number(self.learner.total_ratings as f64),
        );
        root.insert(
            "total_ltr_updates",
            Json::Number(self.learner.total_ltr_updates as f64),
        );
        root.insert(
            "mean_reciprocal_rank",
            Json::Number(round4(self.learner.mean_reciprocal_rank())),
        );
        root.insert(
            "recent_mrr",
            Json::Number(round4(self.learner.recent_mrr())),
        );
        root.insert(
            "avg_click_rank",
            Json::Number(round4(self.learner.avg_click_rank())),
        );

        let mut weights = Vec::with_capacity(NUM_FEATURES);
        for i in 0..NUM_FEATURES {
            let mut item = Json::object();
            item.insert("feature", Json::String(FEATURE_NAMES[i].to_string()));
            item.insert(
                "initial",
                Json::Number(round4(self.learner.initial_weights[i])),
            );
            item.insert("current", Json::Number(round4(self.learner.weights[i])));
            item.insert(
                "delta",
                Json::Number(round4(
                    self.learner.weights[i] - self.learner.initial_weights[i],
                )),
            );
            weights.push(item);
        }
        root.insert("learned_weights", Json::Array(weights));

        let top_pr: Vec<Json> = self
            .index
            .top_pagerank(8)
            .into_iter()
            .map(|d| {
                let mut o = Json::object();
                o.insert("doc_id", Json::Number(d.id as f64));
                o.insert("url", Json::String(d.url.clone()));
                o.insert("title", Json::String(d.title.clone()));
                o.insert("pagerank", Json::Number(round4(d.pagerank)));
                o
            })
            .collect();
        root.insert("top_pagerank", Json::Array(top_pr));

        let top_assoc: Vec<Json> = self
            .learner
            .top_associations(12)
            .into_iter()
            .map(|(src, dst, w)| {
                let mut o = Json::object();
                o.insert("from", Json::String(self.index.display_word(&src)));
                o.insert("to", Json::String(self.index.display_word(&dst)));
                o.insert("weight", Json::Number(round4(w)));
                o
            })
            .collect();
        root.insert("top_term_associations", Json::Array(top_assoc));

        let mut refs: Vec<((String, String), u32)> = self
            .learner
            .reformulations
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        refs.sort_by_key(|a| std::cmp::Reverse(a.1));
        refs.truncate(10);
        let ref_json: Vec<Json> = refs
            .into_iter()
            .map(|((from, to), c)| {
                let mut o = Json::object();
                o.insert("from", Json::String(from));
                o.insert("to", Json::String(to));
                o.insert("count", Json::Number(c as f64));
                o
            })
            .collect();
        root.insert("query_reformulations", Json::Array(ref_json));
        root
    }

    pub fn search_response_json(resp: &SearchResponse, explain: bool) -> Json {
        let mut root = Json::object();
        root.insert("query_id", Json::Number(resp.query_id as f64));
        root.insert("query", Json::String(resp.query.clone()));
        root.insert("query_key", Json::String(resp.query_key.clone()));
        root.insert("adapted", Json::Bool(resp.adapted));
        root.insert("needs_live", Json::Bool(resp.needs_live));
        root.insert("confidence", Json::Number(round4(resp.confidence)));
        root.insert("recurrent_loops", Json::Number(resp.recurrent_loops as f64));
        root.insert("total_matches", Json::Number(resp.total_matches as f64));

        if let Some(ans) = &resp.instant_answer {
            let mut ao = Json::object();
            ao.insert("kind", Json::String(ans.kind.to_string()));
            ao.insert("expression", Json::String(ans.expression.clone()));
            ao.insert("result", Json::String(ans.result.clone()));
            root.insert("instant_answer", ao);
        }

        let expanded: Vec<Json> = resp
            .expanded_terms
            .iter()
            .map(|(term, w)| {
                let mut o = Json::object();
                o.insert("term", Json::String(term.clone()));
                o.insert("weight", Json::Number(round4(*w)));
                o
            })
            .collect();
        root.insert("expanded_terms", Json::Array(expanded));

        let spells: Vec<Json> = resp
            .spell_suggestions
            .iter()
            .map(|(orig, sugg)| {
                let mut o = Json::object();
                o.insert("original", Json::String(orig.clone()));
                o.insert("suggestion", Json::String(sugg.clone()));
                o
            })
            .collect();
        root.insert("spell_suggestions", Json::Array(spells));

        let related: Vec<Json> = resp
            .related_queries
            .iter()
            .map(|q| Json::String(q.clone()))
            .collect();
        root.insert("related_queries", Json::Array(related));

        let hits: Vec<Json> = resp
            .hits
            .iter()
            .map(|h| {
                let mut o = Json::object();
                o.insert("rank", Json::Number(h.rank as f64));
                o.insert("doc_id", Json::Number(h.doc_id as f64));
                o.insert("url", Json::String(h.url.clone()));
                o.insert("title", Json::String(h.title.clone()));
                o.insert("snippet", Json::String(h.snippet.clone()));
                o.insert("score", Json::Number(round4(h.score)));
                o.insert("recurrent_delta", Json::Number(round4(h.recurrent_delta)));
                o.insert("learned", Json::Bool(h.learned));
                o.insert("pagerank", Json::Number(round4(h.pagerank)));
                o.insert("query_doc_ctr", Json::Number(round4(h.query_doc_ctr)));
                o.insert("query_coverage", Json::Number(round4(h.query_coverage)));
                o.insert("matched_terms", Json::Number(h.matched_terms as f64));
                o.insert("expanded_hits", Json::Number(h.expanded_hits as f64));
                o.insert(
                    "provenance",
                    Json::String(h.provenance.as_str().to_string()),
                );
                o.insert("is_live", Json::Bool(h.is_live));
                o.insert("source", Json::String(h.source.clone()));
                if explain {
                    let mut feat_obj = Json::object();
                    let mut contrib_obj = Json::object();
                    for i in 0..NUM_FEATURES {
                        feat_obj.insert(FEATURE_NAMES[i], Json::Number(round4(h.features.0[i])));
                        contrib_obj
                            .insert(FEATURE_NAMES[i], Json::Number(round4(h.contributions[i])));
                    }
                    o.insert("features", feat_obj);
                    o.insert("contributions", contrib_obj);
                    o.insert(
                        "original_terms_matched",
                        Json::Array(
                            h.original_terms_matched
                                .iter()
                                .map(|s| Json::String(s.clone()))
                                .collect(),
                        ),
                    );
                    o.insert(
                        "expanded_terms_matched",
                        Json::Array(
                            h.expanded_terms_matched
                                .iter()
                                .map(|s| Json::String(s.clone()))
                                .collect(),
                        ),
                    );
                }
                o
            })
            .collect();
        root.insert("hits", Json::Array(hits));
        root
    }

    pub fn document_json(&self, doc_id: DocId) -> Option<Json> {
        let doc = self.index.docs.get(&doc_id)?;
        let mut o = Json::object();
        o.insert("doc_id", Json::Number(doc.id as f64));
        o.insert("url", Json::String(doc.url.clone()));
        o.insert("title", Json::String(doc.title.clone()));
        o.insert("description", Json::String(doc.description.clone()));
        o.insert("headings", Json::String(doc.headings.clone()));
        o.insert(
            "provenance",
            Json::String(doc.provenance.as_str().to_string()),
        );
        o.insert("pagerank", Json::Number(round4(doc.pagerank)));
        o.insert(
            "incoming_anchor_count",
            Json::Number(doc.incoming_anchors.len() as f64),
        );
        o.insert(
            "outgoing_link_count",
            Json::Number(doc.outgoing_urls.len() as f64),
        );
        o.insert("depth", Json::Number(doc.depth as f64));
        o.insert("fetched_at", Json::Number(doc.fetched_at as f64));
        if let Some(e) = &doc.etag {
            o.insert("etag", Json::String(e.clone()));
        }
        if let Some(lm) = &doc.last_modified {
            o.insert("last_modified", Json::String(lm.clone()));
        }
        if let Some(stat) = self.learner.doc_stats.get(&doc_id) {
            let mut f = Json::object();
            f.insert("impressions", Json::Number(round4(stat.impressions)));
            f.insert("clicks", Json::Number(round4(stat.clicks)));
            f.insert("skips", Json::Number(round4(stat.skips)));
            f.insert("smoothed_ctr", Json::Number(round4(stat.smoothed_ctr())));
            f.insert("dwell_quality", Json::Number(round4(stat.dwell_quality())));
            f.insert("positive_votes", Json::Number(round4(stat.positive_votes)));
            f.insert("negative_votes", Json::Number(round4(stat.negative_votes)));
            o.insert("feedback", f);
        }
        Some(o)
    }
}

pub fn tls_backend_name() -> &'static str {
    if cfg!(feature = "rustls-tls") {
        "rustls + aws-lc-rs (built-in TLS 1.3/1.2, post-quantum)"
    } else {
        "openssl-pipe (build with --features rustls-tls for built-in TLS)"
    }
}

pub fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}
