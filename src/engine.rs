//! High-level Cairn search engine facade (v0.2.0):
//! WAL replay & compaction, retrieval candidate cache, Top-K partial sort,
//! conditional-GET + sitemap crawling, instant answers, autocomplete, and safety checks.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::crawler::{self, CrawlConfig, CrawlReport, CrawledPage};
use crate::html::build_snippet;
use crate::index::{CandidateMatch, DocId, Document, ParsedQuery, SearchIndex};
use crate::instant::{compute_instant_answer, InstantAnswer};
use crate::json::Json;
use crate::learning::{
    unix_now, FeedbackOutcome, LearningEngine, RankFeatures, FEATURE_NAMES, NUM_FEATURES,
};
use crate::live::{live_keyword_search, LiveSearchResult};
use crate::safety::inspect_url_safety;
use crate::storage::{load_state, save_state};
use crate::text::fnv1a_64;
use crate::wal::{append_wal, clear_wal, read_wal, wal_size_bytes, WalOp};

const MAX_RETRIEVAL_CACHE: usize = 256;
const WAL_AUTO_COMPACT_BYTES: u64 = 4 * 1024 * 1024;

/// Single ranked search hit with optional per-feature explanation.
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
    pub query_doc_ctr: f64,
}

/// Complete response from executing a search query.
#[derive(Debug, Clone)]
pub struct SearchResponse {
    pub query_id: u64,
    pub query: String,
    pub total_matches: usize,
    pub hits: Vec<SearchHit>,
    pub expanded_terms: Vec<(String, f64)>,
    pub spell_suggestions: Vec<(String, String)>,
    pub related_queries: Vec<String>,
    pub instant_answer: Option<InstantAnswer>,
    pub recurrent_loops: u8,
    pub adapted: bool,
}

/// Instant suggestion bundle returned as the user types.
#[derive(Debug, Clone, Default)]
pub struct SuggestResponse {
    pub instant_answer: Option<InstantAnswer>,
    pub suggestions: Vec<String>,
}

/// Main Cairn engine combining the inverted index, online learner, WAL, and fast retrieval cache.
pub struct CairnEngine {
    pub index: SearchIndex,
    pub learner: LearningEngine,
    pub state_path: Option<PathBuf>,
    retrieval_cache: HashMap<String, Vec<CandidateMatch>>,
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
            retrieval_cache: HashMap::new(),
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
                    index.upsert_page(&page);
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
                    if index.docs.contains_key(&doc_id) {
                        let keys = index
                            .doc_key_stems
                            .get(&doc_id)
                            .cloned()
                            .unwrap_or_default();
                        let _ = learner.record_rating(query_id, doc_id, rating, &keys);
                    }
                }
                WalOp::ResetLearning => learner.reset(),
            }
        }
        if docs_dirty {
            index.finalize_incremental();
        }

        Ok(Self {
            index,
            learner,
            state_path: Some(path),
            retrieval_cache: HashMap::new(),
        })
    }

    /// Persist full binary snapshot atomically and clear any replayed WAL.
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
        self.state_path
            .as_deref()
            .map(wal_size_bytes)
            .unwrap_or(0)
    }

    /// Snapshot adaptive priorities and conditional-GET validators so crawling can run without holding a lock.
    pub fn prepare_crawl(&self) -> (HashMap<String, f64>, crawler::UrlValidators) {
        let doc_urls: HashMap<DocId, String> = self
            .index
            .docs
            .iter()
            .map(|(&id, doc)| (id, doc.url.clone()))
            .collect();
        (self.learner.crawl_priorities(&doc_urls), self.index.url_validators())
    }

    /// Merge pages discovered by an external crawl into the index, preserving existing anchors.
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
            self.index.upsert_page(page);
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

    /// Execute a search with instant answers, query operators, retrieval caching, and partial Top-K sorting.
    pub fn search(&mut self, query: &str, limit: usize, adapt: bool) -> SearchResponse {
        let trimmed = query.trim();
        let instant_answer = compute_instant_answer(trimmed);
        let parsed_q = ParsedQuery::parse(trimmed);
        let q_stems = parsed_q.positive_stems.clone();
        let sig = if q_stems.is_empty() {
            String::new()
        } else {
            let mut sorted = q_stems.clone();
            sorted.sort();
            sorted.join(" ")
        };
        let now = unix_now();

        let expanded_terms = if adapt && !q_stems.is_empty() {
            self.learner.expanded_terms(&q_stems.join(" "), 5)
        } else {
            Vec::new()
        };

        // Fast candidate cache keyed by query + expansion terms (invalidated on index/learning mutations).
        let cache_key = format!(
            "{}|{:?}",
            trimmed,
            expanded_terms
                .iter()
                .map(|(t, w)| (t.as_str(), (*w * 100.0) as i32))
                .collect::<Vec<_>>()
        );
        let candidates = if let Some(cached) = self.retrieval_cache.get(&cache_key) {
            cached.clone()
        } else {
            let computed = self.index.retrieve_candidates(trimmed, &expanded_terms);
            if self.retrieval_cache.len() >= MAX_RETRIEVAL_CACHE {
                self.retrieval_cache.clear();
            }
            self.retrieval_cache.insert(cache_key, computed.clone());
            computed
        };
        let total_matches = candidates.len();

        let weights = if adapt {
            self.learner.weights
        } else {
            self.learner.initial_weights
        };

        let loops = self.learner.recurrent.loop_count;
        let mut scored: Vec<(f64, f64, RankFeatures, [f64; NUM_FEATURES], CandidateMatch)> =
            Vec::with_capacity(candidates.len());

        for cand in candidates {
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
                self.learner
                    .learned_features(&sig, &q_stems, cand.doc_id, key_stems, doc.fetched_at, now)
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
                self.learner.recurrent.forward(&features.0, loops).0
            } else {
                0.0
            };
            total_score += rec_delta;
            scored.push((total_score, rec_delta, features, contributions, cand));
        }

        // Elastic latent refinement pass (`k >= 2`): re-inject top concept stems from pass-1
        // leaders back into remaining candidates so semantically related pages surface cleanly.
        if adapt && loops >= 2 && scored.len() > 2 {
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut concept_counts: HashMap<&str, usize> = HashMap::new();
            for item in scored.iter().take(3) {
                if let Some(ks) = self.index.doc_key_stems.get(&item.4.doc_id) {
                    for s in ks.iter().take(8) {
                        if !q_stems.contains(s) {
                            *concept_counts.entry(s.as_str()).or_insert(0) += 1;
                        }
                    }
                }
            }
            let centroid: Vec<&str> = concept_counts
                .into_iter()
                .filter(|(_, c)| *c >= 2)
                .map(|(s, _)| s)
                .take(4)
                .collect();
            if !centroid.is_empty() {
                let loop_gain = 0.04 * (loops.saturating_sub(1) as f64);
                for item in &mut scored {
                    if let Some(ks) = self.index.doc_key_stems.get(&item.4.doc_id) {
                        let overlap = centroid
                            .iter()
                            .filter(|c| ks.iter().any(|s| s.as_str() == **c))
                            .count();
                        if overlap > 0 {
                            let boost = loop_gain * (overlap as f64 / centroid.len() as f64);
                            item.0 += boost;
                            item.1 += boost;
                        }
                    }
                }
            }
        }

        // Fast Top-K partial selection when total matches exceeds requested limit.
        let top_n = limit.clamp(1, 100);
        if scored.len() > top_n {
            scored.select_nth_unstable_by(top_n, |a, b| b.0.total_cmp(&a.0));
            scored.truncate(top_n);
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));

        let displayed_for_log: Vec<(DocId, RankFeatures)> = scored
            .iter()
            .map(|(_, _, feat, _, cand)| (cand.doc_id, *feat))
            .collect();

        let query_id = if adapt && !q_stems.is_empty() {
            self.learner.record_search(trimmed, displayed_for_log)
        } else {
            0
        };

        let mut hits = Vec::with_capacity(scored.len());
        for (idx, (score, recurrent_delta, features, contributions, cand)) in
            scored.into_iter().enumerate()
        {
            if let Some(doc) = self.index.docs.get(&cand.doc_id) {
                let learned = self
                    .learner
                    .doc_stats
                    .get(&cand.doc_id)
                    .is_some_and(|st| st.clicks > 0.01 || st.positive_votes > 0.01);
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
                    query_doc_ctr: features.0[5],
                });
            }
        }

        // Fast BK-tree + trigram spelling suggestions for sparse queries.
        let mut spell_suggestions = Vec::new();
        if hits.len() < 3 && instant_answer.is_none() {
            for raw_word in trimmed.split_whitespace() {
                if raw_word.starts_with('-')
                    || raw_word.contains(':')
                    || raw_word.ends_with('*')
                {
                    continue;
                }
                let clean: String = raw_word
                    .chars()
                    .filter(|c| c.is_alphanumeric())
                    .collect();
                if let Some(suggestion) = self.index.suggest_spelling(&clean) {
                    spell_suggestions.push((clean, suggestion));
                }
            }
        }

        let related_queries = self.learner.related_queries(trimmed, 4);
        let expanded_terms_display: Vec<(String, f64)> = expanded_terms
            .iter()
            .map(|(stem, w)| (self.index.display_word(stem), *w))
            .collect();

        SearchResponse {
            query_id,
            query: trimmed.to_string(),
            total_matches,
            hits,
            expanded_terms: expanded_terms_display,
            spell_suggestions,
            related_queries,
            instant_answer,
            recurrent_loops: loops,
            adapted: adapt,
        }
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

        // 1. Matching document titles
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
        // 2. Learned reformulations matching prefix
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
        // 3. Fast BK-tree/trigram vocab prefix completions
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
        self.state_path
            .as_ref()
            .map(|p| (p.clone(), crate::storage::serialize_state(&self.index, &self.learner)))
    }

    /// Record click feedback and append to WAL in O(1) microseconds (auto-compacting past threshold).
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
        if !self.index.docs.contains_key(&doc_id) {
            return Err(format!("doc_id {doc_id} not found in index"));
        }
        let key_stems = self
            .index
            .doc_key_stems
            .get(&doc_id)
            .cloned()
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

    /// Ingest live web keyword search hits into the local BM25F + PageRank index so Cairn
    /// can answer any fresh query immediately and keep learning from user clicks offline.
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
            self.index.upsert_page(&page);
            if let Some(path) = &self.state_path {
                let _ = append_wal(
                    path,
                    &WalOp::UpsertDoc {
                        url: page.url,
                        title: page.title,
                        description: page.description,
                        headings: page.headings,
                        body: page.body,
                        fetched_at: page.fetched_at,
                        depth: page.depth.min(u8::MAX as usize) as u8,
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

    /// Query live public web search sources, ingest hits into Cairn's local index, and save.
    pub fn live_search_and_learn(&mut self, query: &str, limit: usize) -> usize {
        let hits = live_keyword_search(query, limit);
        let added = self.ingest_live_results(&hits);
        if added > 0 {
            let _ = self.save();
        }
        added
    }

    pub fn document(&self, doc_id: DocId) -> Option<&Document> {
        self.index.docs.get(&doc_id)
    }

    pub fn stats_json(&self) -> Json {
        let mut root = Json::object();
        root.insert("version", Json::String(env!("CARGO_PKG_VERSION").to_string()));
        root.insert("documents", Json::Number(self.index.doc_count() as f64));
        root.insert("unique_terms", Json::Number(self.index.term_count() as f64));
        root.insert("vocabulary_size", Json::Number(self.index.vocab.len() as f64));
        root.insert("wal_bytes", Json::Number(self.wal_bytes() as f64));
        root.insert("tls_backend", Json::String(tls_backend_name().to_string()));
        root.insert("recurrent_loops", Json::Number(self.learner.recurrent.loop_count as f64));
        root.insert("recurrent_updates", Json::Number(self.learner.recurrent.updates as f64));
        root.insert("total_searches", Json::Number(self.learner.total_searches as f64));
        root.insert("total_clicks", Json::Number(self.learner.total_clicks as f64));
        root.insert("total_ratings", Json::Number(self.learner.total_ratings as f64));
        root.insert("total_ltr_updates", Json::Number(self.learner.total_ltr_updates as f64));
        root.insert("mean_reciprocal_rank", Json::Number(round4(self.learner.mean_reciprocal_rank())));
        root.insert("recent_mrr", Json::Number(round4(self.learner.recent_mrr())));
        root.insert("avg_click_rank", Json::Number(round4(self.learner.avg_click_rank())));

        let mut weights = Vec::with_capacity(NUM_FEATURES);
        for i in 0..NUM_FEATURES {
            let mut item = Json::object();
            item.insert("feature", Json::String(FEATURE_NAMES[i].to_string()));
            item.insert("initial", Json::Number(round4(self.learner.initial_weights[i])));
            item.insert("current", Json::Number(round4(self.learner.weights[i])));
            item.insert(
                "delta",
                Json::Number(round4(self.learner.weights[i] - self.learner.initial_weights[i])),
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
        root.insert("adapted", Json::Bool(resp.adapted));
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
                o.insert("matched_terms", Json::Number(h.matched_terms as f64));
                o.insert("expanded_hits", Json::Number(h.expanded_hits as f64));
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
        o.insert("pagerank", Json::Number(round4(doc.pagerank)));
        o.insert("incoming_anchor_count", Json::Number(doc.incoming_anchors.len() as f64));
        o.insert("outgoing_link_count", Json::Number(doc.outgoing_urls.len() as f64));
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
