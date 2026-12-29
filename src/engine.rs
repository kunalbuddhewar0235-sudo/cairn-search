//! High-level Cairn search engine facade coordinating crawling, indexing,
//! adaptive learning-to-rank, query expansion, and persistence.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::crawler::{self, CrawlConfig, CrawlReport};
use crate::html::build_snippet;
use crate::index::{DocId, Document, SearchIndex};
use crate::json::Json;
use crate::learning::{
    unix_now, FeedbackOutcome, LearningEngine, RankFeatures, FEATURE_NAMES, NUM_FEATURES,
};
use crate::storage::{load_state, save_state};

/// Single ranked search hit with optional per-feature explanation.
#[derive(Debug, Clone)]
pub struct SearchHit {
    pub rank: usize,
    pub doc_id: DocId,
    pub url: String,
    pub title: String,
    pub snippet: String,
    pub score: f64,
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
    pub adapted: bool,
}

/// Main Cairn engine combining the inverted index, online learner, and optional disk backing.
pub struct CairnEngine {
    pub index: SearchIndex,
    pub learner: LearningEngine,
    pub state_path: Option<PathBuf>,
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
        }
    }

    /// Open an engine backed by `state_path`, loading existing state if present.
    pub fn open(state_path: impl AsRef<Path>) -> Result<Self, String> {
        let path = state_path.as_ref().to_path_buf();
        if path.exists() {
            let (index, learner) = load_state(&path)?;
            Ok(Self {
                index,
                learner,
                state_path: Some(path),
            })
        } else {
            Ok(Self::new(Some(path)))
        }
    }

    /// Persist current index and learning state if a state path is configured.
    pub fn save(&self) -> Result<(), String> {
        match &self.state_path {
            Some(path) => save_state(path, &self.index, &self.learner),
            None => Ok(()),
        }
    }

    /// Crawl `seeds` using adaptive priorities learned from past user searches,
    /// index all discovered pages, preserve prior anchor text, and recompute PageRank.
    pub fn crawl(&mut self, seeds: &[String], config: &CrawlConfig) -> CrawlReport {
        let doc_urls: HashMap<DocId, String> = self
            .index
            .docs
            .iter()
            .map(|(&id, doc)| (id, doc.url.clone()))
            .collect();
        let priorities = self.learner.crawl_priorities(&doc_urls);

        let report = crawler::crawl(seeds, config, &priorities);

        // Preserve existing anchors while merging in newly crawled anchors.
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
        report
    }

    /// Run a search query. When `adapt` is true, learned LTR weights, CTR, dwell,
    /// term associations, and exploration bonuses all shape the ranking.
    pub fn search(&mut self, query: &str, limit: usize, adapt: bool) -> SearchResponse {
        let trimmed = query.trim();
        let parsed_q = crate::index::ParsedQuery::parse(trimmed);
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

        let candidates = self.index.retrieve_candidates(trimmed, &expanded_terms);
        let total_matches = candidates.len();

        let weights = if adapt {
            self.learner.weights
        } else {
            self.learner.initial_weights
        };

        let mut scored: Vec<(f64, RankFeatures, [f64; NUM_FEATURES], crate::index::CandidateMatch)> =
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
            scored.push((total_score, features, contributions, cand));
        }

        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let top_n = limit.clamp(1, 100);
        scored.truncate(top_n);

        let displayed_for_log: Vec<(DocId, RankFeatures)> = scored
            .iter()
            .map(|(_, feat, _, cand)| (cand.doc_id, *feat))
            .collect();

        let query_id = if adapt && !q_stems.is_empty() {
            self.learner.record_search(trimmed, displayed_for_log)
        } else {
            0
        };

        let mut hits = Vec::with_capacity(scored.len());
        for (idx, (score, features, contributions, cand)) in scored.into_iter().enumerate() {
            if let Some(doc) = self.index.docs.get(&cand.doc_id) {
                hits.push(SearchHit {
                    rank: idx + 1,
                    doc_id: cand.doc_id,
                    url: doc.url.clone(),
                    title: doc.title.clone(),
                    snippet: build_snippet(&doc.body, &doc.description, trimmed, 190),
                    score,
                    pagerank: doc.pagerank,
                    features,
                    contributions,
                    matched_terms: cand.matched_terms,
                    expanded_hits: cand.expanded_hits,
                    query_doc_ctr: features.0[5],
                });
            }
        }

        // Spelling suggestions for unknown positive query words when results are sparse.
        let mut spell_suggestions = Vec::new();
        if hits.len() < 3 {
            for raw_word in trimmed.split_whitespace() {
                if raw_word.starts_with('-')
                    || raw_word.to_ascii_lowercase().starts_with("site:")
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

        // Map stems back to most frequent corpus surface words for human-friendly display.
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
            adapted: adapt,
        }
    }

    /// Serialize current state into bytes so callers can flush to disk outside locks.
    pub fn serialize_snapshot(&self) -> Option<(PathBuf, Vec<u8>)> {
        self.state_path
            .as_ref()
            .map(|p| (p.clone(), crate::storage::serialize_state(&self.index, &self.learner)))
    }

    /// Record a click on a document from a recent query, updating LTR weights & associations.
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
        self.learner
            .record_click(query_id, doc_id, dwell_secs, &key_stems)
    }

    /// Convenience helper for CLI click feedback by 1-based rank.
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

    /// Record an explicit thumbs-up (`+1`) or thumbs-down (`-1`) rating.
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
        Ok(self
            .learner
            .record_rating(query_id, doc_id, rating, &key_stems))
    }

    /// Reset all learned weights and interaction stats while keeping crawled pages.
    pub fn reset_learning(&mut self) {
        self.learner.reset();
    }

    pub fn document(&self, doc_id: DocId) -> Option<&Document> {
        self.index.docs.get(&doc_id)
    }

    /// Build a JSON summary of engine health, quality metrics, learned weights, and associations.
    pub fn stats_json(&self) -> Json {
        let mut root = Json::object();
        root.insert("documents", Json::Number(self.index.doc_count() as f64));
        root.insert("unique_terms", Json::Number(self.index.term_count() as f64));
        root.insert("vocabulary_size", Json::Number(self.index.vocab.len() as f64));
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
                o.insert("from", Json::String(src));
                o.insert("to", Json::String(dst));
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
        root.insert("total_matches", Json::Number(resp.total_matches as f64));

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

pub fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}
