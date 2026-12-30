//! Online self-improvement engine for Cairn.
//!
//! Cairn improves the more you use it through five coupled pure-Rust mechanisms:
//! 1. **Time-decayed Bayesian CTR & dwell-time tracking** per `(query_signature, doc_id)` and globally.
//! 2. **Pairwise online Learning-to-Rank (RankNet-style logistic SGD)** updating a 12-feature
//!    weight vector whenever a user clicks a result, skips higher-ranked results, or rates a doc.
//! 3. **Query-to-document term-association graph** powering transparent soft query expansion.
//! 4. **Strict session reformulation learning** discovering bridge terms only from unsatisfied
//!    searches refined into successful related queries.
//! 5. **Adaptive crawl prioritization** feeding learned quality signals back into the web crawler.

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::index::DocId;
use crate::recurrent::ElasticRecurrentRanker;
use crate::text::{levenshtein, query_signature, unique_stems};

pub const NUM_FEATURES: usize = 12;

pub const FEATURE_NAMES: [&str; NUM_FEATURES] = [
    "bm25f",
    "phrase_proximity",
    "title_coverage",
    "anchor_match",
    "pagerank",
    "query_doc_ctr",
    "doc_global_quality",
    "dwell_quality",
    "recency_freshness",
    "semantic_boost",
    "url_depth_score",
    "exploration_bonus",
];

/// Conservative starting weights anchored strongly on lexical relevance before user feedback.
pub const INITIAL_WEIGHTS: [f64; NUM_FEATURES] = [
    3.00, // bm25f
    1.25, // phrase_proximity
    1.15, // title_coverage
    0.65, // anchor_match
    0.45, // pagerank
    1.20, // query_doc_ctr
    0.20, // doc_global_quality (kept small so unrelated popular docs never dominate)
    0.65, // dwell_quality
    0.15, // recency_freshness
    0.55, // semantic_boost
    0.20, // url_depth_score
    0.25, // exploration_bonus
];

const DECAY_HALF_LIFE_SECS: f64 = 30.0 * 86_400.0;
const SESSION_REFORMULATION_WINDOW_SECS: u64 = 300;
const MAX_QUERY_SNAPSHOTS: usize = 512;
const MAX_REFORMULATIONS: usize = 256;
const MAX_ASSOC_EDGES_PER_TERM: usize = 64;
const MAX_RECENT_RR: usize = 50;

/// Named 12-dimensional ranking feature vector.
#[derive(Debug, Clone, Copy, Default)]
pub struct RankFeatures(pub [f64; NUM_FEATURES]);

impl RankFeatures {
    pub fn dot(&self, weights: &[f64; NUM_FEATURES]) -> f64 {
        self.0
            .iter()
            .zip(weights.iter())
            .map(|(x, w)| x * w)
            .sum()
    }

    pub fn to_named_pairs(&self) -> Vec<(&'static str, f64)> {
        FEATURE_NAMES
            .iter()
            .copied()
            .zip(self.0.iter().copied())
            .collect()
    }
}

/// Time-decayed feedback counters for a `(query, doc)` pair or global document.
#[derive(Debug, Clone, Default)]
pub struct FeedbackStat {
    pub impressions: f64,
    pub clicks: f64,
    pub skips: f64,
    pub dwell_sum_secs: f64,
    pub dwell_count: f64,
    pub positive_votes: f64,
    pub negative_votes: f64,
    pub last_updated: u64,
}

impl FeedbackStat {
    pub fn apply_decay(&mut self, now: u64) {
        if self.last_updated == 0 || now <= self.last_updated {
            self.last_updated = now;
            return;
        }
        let dt = (now - self.last_updated) as f64;
        let factor = 0.5_f64.powf(dt / DECAY_HALF_LIFE_SECS);
        self.impressions *= factor;
        self.clicks *= factor;
        self.skips *= factor;
        self.dwell_sum_secs *= factor;
        self.dwell_count *= factor;
        self.positive_votes *= factor;
        self.negative_votes *= factor;
        self.last_updated = now;
    }

    pub fn is_negligible(&self) -> bool {
        self.impressions < 0.05
            && self.clicks < 0.01
            && self.skips < 0.05
            && self.positive_votes < 0.01
            && self.negative_votes < 0.01
    }

    /// Smoothed Bayesian click-through rate in `[0, 1]`.
    pub fn smoothed_ctr(&self) -> f64 {
        let prior_strength = 4.0;
        let prior_ctr = 0.12;
        ((self.clicks + prior_strength * prior_ctr)
            / (self.impressions + self.skips * 0.5 + prior_strength))
            .clamp(0.0, 1.0)
    }

    /// Normalized dwell satisfaction in `[0, 1]`.
    pub fn dwell_quality(&self) -> f64 {
        if self.dwell_count < 0.1 {
            return 0.0;
        }
        let avg = self.dwell_sum_secs / self.dwell_count;
        (1.0 - (-avg / 18.0).exp()).clamp(0.0, 1.0)
    }

    /// Combined global quality combining smoothed CTR and explicit votes in `[-1, 1]`.
    pub fn quality_score(&self) -> f64 {
        let ctr_signal = (self.smoothed_ctr() - 0.12) * 2.5;
        let vote_total = self.positive_votes + self.negative_votes;
        let vote_signal = if vote_total > 0.0 {
            (self.positive_votes - self.negative_votes) / (vote_total + 1.5)
        } else {
            0.0
        };
        (ctr_signal + vote_signal).clamp(-1.0, 1.0)
    }
}

/// Snapshot of a served query so click/rate events train on exact displayed features.
#[derive(Debug, Clone)]
pub struct QuerySnapshot {
    pub query_id: u64,
    pub raw_query: String,
    pub signature: String,
    pub stems: Vec<String>,
    pub timestamp: u64,
    pub displayed: Vec<(DocId, RankFeatures)>,
    pub clicked_docs: HashSet<DocId>,
}

/// Metadata about the previous query in the session for strict reformulation detection.
#[derive(Debug, Clone)]
pub struct LastQueryState {
    pub query_id: u64,
    pub raw_query: String,
    pub stems: Vec<String>,
    pub timestamp: u64,
    pub result_count: usize,
    pub had_click: bool,
}

/// Recorded click feedback summary.
#[derive(Debug, Clone)]
pub struct FeedbackOutcome {
    pub query_id: u64,
    pub doc_id: DocId,
    pub pair_updates: usize,
    pub associations_updated: usize,
    pub new_query_doc_ctr: f64,
    pub deduplicated: bool,
}

/// Persisted online learning state.
#[derive(Debug, Clone)]
pub struct LearningEngine {
    pub weights: [f64; NUM_FEATURES],
    pub initial_weights: [f64; NUM_FEATURES],
    pub learning_rate: f64,
    pub l2_reg: f64,
    pub next_query_id: u64,
    pub total_searches: u64,
    pub total_clicks: u64,
    pub total_ratings: u64,
    pub total_ltr_updates: u64,
    /// Online quality tracking (proves ranking improvement numerically over time)
    pub click_rank_sum: u64,
    pub reciprocal_rank_sum: f64,
    pub recent_rr: VecDeque<f64>,
    /// `query_signature -> (doc_id -> FeedbackStat)`
    pub query_doc_stats: HashMap<String, HashMap<DocId, FeedbackStat>>,
    /// `doc_id -> FeedbackStat` across all queries
    pub doc_stats: HashMap<DocId, FeedbackStat>,
    /// `query_stem -> (associated_stem -> weight)`
    pub term_associations: HashMap<String, HashMap<String, f64>>,
    /// `(from_query, to_query) -> count` reformulation transitions
    pub reformulations: HashMap<(String, String), u32>,
    /// Recent issued queries (persisted last 64 for cross-process CLI feedback)
    pub recent_queries: VecDeque<QuerySnapshot>,
    /// Last query seen for session reformulation detection
    pub last_query: Option<LastQueryState>,
    /// Dory-2.0-inspired shared-weight Elastic Latent Recurrent Ranker (`k ∈ {1..=4}`).
    pub recurrent: ElasticRecurrentRanker,
}

impl Default for LearningEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl LearningEngine {
    pub fn new() -> Self {
        Self {
            weights: INITIAL_WEIGHTS,
            initial_weights: INITIAL_WEIGHTS,
            learning_rate: 0.14,
            l2_reg: 0.015,
            next_query_id: 1,
            total_searches: 0,
            total_clicks: 0,
            total_ratings: 0,
            total_ltr_updates: 0,
            click_rank_sum: 0,
            reciprocal_rank_sum: 0.0,
            recent_rr: VecDeque::new(),
            query_doc_stats: HashMap::new(),
            doc_stats: HashMap::new(),
            term_associations: HashMap::new(),
            reformulations: HashMap::new(),
            recent_queries: VecDeque::new(),
            last_query: None,
            recurrent: ElasticRecurrentRanker::new(),
        }
    }

    pub fn reset(&mut self) {
        let keep_k = self.recurrent.loop_count;
        *self = Self::new();
        self.recurrent.set_loops(keep_k);
    }

    /// Lifetime Mean Reciprocal Rank across recorded clicks (`[0, 1]`, higher is better).
    pub fn mean_reciprocal_rank(&self) -> f64 {
        if self.total_clicks == 0 {
            0.0
        } else {
            self.reciprocal_rank_sum / self.total_clicks as f64
        }
    }

    /// Rolling MRR over the last 50 clicks (`[0, 1]`, higher is better).
    pub fn recent_mrr(&self) -> f64 {
        if self.recent_rr.is_empty() {
            0.0
        } else {
            self.recent_rr.iter().sum::<f64>() / self.recent_rr.len() as f64
        }
    }

    /// Average 1-based rank of clicked results (lower is better).
    pub fn avg_click_rank(&self) -> f64 {
        if self.total_clicks == 0 {
            0.0
        } else {
            self.click_rank_sum as f64 / self.total_clicks as f64
        }
    }

    /// Suggest learned expansion terms for `query` from the term-association graph.
    /// Excludes generic bridge words and caps weights strictly so expansion only refines eligible docs.
    pub fn expanded_terms(&self, query: &str, max_terms: usize) -> Vec<(String, f64)> {
        let stems: Vec<String> = unique_stems(query)
            .into_iter()
            .filter(|s| !is_generic_bridge_stem(s))
            .collect();
        if stems.is_empty() {
            return Vec::new();
        }
        let mut scores: HashMap<String, (f64, usize)> = HashMap::new();
        for stem in &stems {
            if let Some(edges) = self.term_associations.get(stem) {
                for (target, &w) in edges {
                    if !stems.contains(target) && !is_generic_bridge_stem(target) && w >= 0.45 {
                        let entry = scores.entry(target.clone()).or_insert((0.0, 0));
                        entry.0 += w;
                        entry.1 += 1;
                    }
                }
            }
        }
        let q_len = stems.len() as f64;
        let min_coverage = if stems.len() >= 2 { 2 } else { 1 };
        let mut pairs: Vec<(String, f64)> = scores
            .into_iter()
            .filter(|(_, (_, count))| *count >= min_coverage)
            .map(|(t, (raw, count))| {
                let coverage = count as f64 / q_len;
                let norm = raw / (raw + 6.0);
                (t, (norm * coverage * 0.22).min(0.16))
            })
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        pairs.truncate(max_terms);
        pairs
    }

    /// Return learned related queries discovered from unsatisfied query reformulations.
    pub fn related_queries(&self, query: &str, limit: usize) -> Vec<String> {
        let sig = query_signature(query);
        let mut candidates: Vec<(String, u32)> = self
            .reformulations
            .iter()
            .filter_map(|((from, to), &count)| {
                if query_signature(from) == sig && query_signature(to) != sig {
                    Some((to.clone(), count))
                } else {
                    None
                }
            })
            .collect();
        candidates.sort_by_key(|a| std::cmp::Reverse(a.1));
        candidates.truncate(limit);
        candidates.into_iter().map(|(q, _)| q).collect()
    }

    /// Compute the adaptive learning features for a candidate document.
    /// Keeps CTR and dwell strictly query-conditioned while minimizing global popularity bleed.
    pub fn learned_features(
        &self,
        signature: &str,
        query_stems: &[String],
        doc_id: DocId,
        doc_key_stems: &[String],
        fetched_at: u64,
        now: u64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let qd = self
            .query_doc_stats
            .get(signature)
            .and_then(|m| m.get(&doc_id));
        let dg = self.doc_stats.get(&doc_id);

        let query_doc_ctr = qd.map(|s| s.smoothed_ctr()).unwrap_or(0.12);
        // Tightly cap global document quality so unrelated popular docs never dominate new topics.
        let doc_global_quality = dg.map(|s| s.quality_score() * 0.22).unwrap_or(0.0);
        let dwell_quality = qd
            .map(|s| s.dwell_quality())
            .filter(|&v| v > 0.0)
            .or_else(|| dg.map(|s| s.dwell_quality() * 0.06))
            .unwrap_or(0.0);

        let age_days = now.saturating_sub(fetched_at) as f64 / 86_400.0;
        let recency_freshness = (-age_days / 45.0).exp().clamp(0.0, 1.0);

        let mut query_match_sum = 0.0;
        for qs in query_stems {
            if is_generic_bridge_stem(qs) {
                continue;
            }
            let mut per_stem = 0.0;
            if let Some(edges) = self.term_associations.get(qs) {
                for ds in doc_key_stems {
                    if !is_generic_bridge_stem(ds)
                        && let Some(&w) = edges.get(ds)
                    {
                        per_stem += w;
                    }
                }
            }
            if per_stem > 0.0 {
                query_match_sum += per_stem / (per_stem + 5.0);
            }
        }
        let semantic_boost = if !query_stems.is_empty() {
            let coverage = query_match_sum / query_stems.len() as f64;
            let agreeing = query_stems
                .iter()
                .filter(|qs| {
                    !is_generic_bridge_stem(qs)
                        && self.term_associations.get(*qs).is_some_and(|edges| {
                            doc_key_stems
                                .iter()
                                .any(|ds| !is_generic_bridge_stem(ds) && edges.contains_key(ds))
                        })
                })
                .count();
            if query_stems.len() >= 2 && agreeing < query_stems.len() {
                (coverage * 0.20).clamp(0.0, 1.0)
            } else {
                coverage.clamp(0.0, 1.0)
            }
        } else {
            0.0
        };

        let imps = qd.map(|s| s.impressions).unwrap_or(0.0);
        let q_total_imps: f64 = self
            .query_doc_stats
            .get(signature)
            .map(|m| m.values().map(|s| s.impressions).sum())
            .unwrap_or(0.0);
        let exploration_bonus = if q_total_imps > 1.0 {
            ((q_total_imps.ln_1p() / (imps + 1.0)).sqrt() * 0.20).clamp(0.0, 1.0)
        } else {
            0.20
        };

        (
            query_doc_ctr,
            doc_global_quality,
            dwell_quality,
            recency_freshness,
            semantic_boost,
            exploration_bonus,
        )
    }

    pub fn score(&self, features: &RankFeatures) -> f64 {
        features.dot(&self.weights)
    }

    /// Replace the displayed document list on an existing active query snapshot without
    /// logging a duplicate search or triggering a self-reformulation (used when background
    /// live results arrive for the exact same query_id).
    pub fn update_displayed_snapshot(
        &mut self,
        query_id: u64,
        displayed: Vec<(DocId, RankFeatures)>,
    ) -> bool {
        if query_id == 0 {
            return false;
        }
        if let Some(snap) = self
            .recent_queries
            .iter_mut()
            .find(|q| q.query_id == query_id)
        {
            let now = unix_now();
            let sig = snap.signature.clone();
            let existing_ids: HashSet<DocId> = snap.displayed.iter().map(|(d, _)| *d).collect();
            for (doc_id, _) in &displayed {
                if !existing_ids.contains(doc_id) {
                    let qd = self
                        .query_doc_stats
                        .entry(sig.clone())
                        .or_default()
                        .entry(*doc_id)
                        .or_default();
                    qd.apply_decay(now);
                    qd.impressions += 1.0;

                    let dg = self.doc_stats.entry(*doc_id).or_default();
                    dg.apply_decay(now);
                    dg.impressions += 1.0;
                }
            }
            snap.displayed = displayed;
            return true;
        }
        false
    }

    /// Record impressions for a served search result list and detect genuine reformulations
    /// using discriminative Jaccard overlap (plus separate strict spelling-correction check).
    /// Zero-stem queries (e.g., `"the and of"`) return `0` and are not logged.
    pub fn record_search(
        &mut self,
        raw_query: &str,
        displayed: Vec<(DocId, RankFeatures)>,
    ) -> u64 {
        let stems = unique_stems(raw_query);
        if stems.is_empty() {
            return 0;
        }
        let now = unix_now();
        let query_id = self.next_query_id;
        self.next_query_id = self.next_query_id.saturating_add(1);
        self.total_searches = self.total_searches.saturating_add(1);

        let signature = query_signature(raw_query);
        let result_count = displayed.len();

        // Only record a reformulation when:
        // 1. Previous query occurred inside the session window,
        // 2. Previous query was *unsatisfied* (no click),
        // 3. New query actually returned results (> 0 hits, ignoring typos like "cralwer"),
        // 4. Queries pass strict Jaccard overlap on discriminative tokens OR genuine spelling correction.
        if let Some(prev) = self.last_query.take() {
            let prev_sig = query_signature(&prev.raw_query);
            let within_window =
                now.saturating_sub(prev.timestamp) <= SESSION_REFORMULATION_WINDOW_SECS;

            if within_window
                && !prev.had_click
                && result_count > 0
                && prev_sig != signature
                && (is_genuine_reformulation(&prev.stems, &stems)
                    || is_genuine_spelling_correction(&prev.raw_query, raw_query))
            {
                let key = (prev.raw_query.trim().to_string(), raw_query.trim().to_string());
                if self.reformulations.len() < MAX_REFORMULATIONS
                    || self.reformulations.contains_key(&key)
                {
                    *self.reformulations.entry(key).or_insert(0) += 1;
                }
                // Only reinforce novel discriminative terms conservatively (never cross-product generic words).
                let prev_disc: Vec<&String> = prev
                    .stems
                    .iter()
                    .filter(|s| !is_generic_bridge_stem(s) && !stems.contains(*s))
                    .collect();
                let next_disc: Vec<&String> = stems
                    .iter()
                    .filter(|s| !is_generic_bridge_stem(s) && !prev.stems.contains(*s))
                    .collect();
                if prev_disc.len() <= 2 && next_disc.len() <= 2 {
                    for ps in &prev_disc {
                        for ns in &next_disc {
                            let entry = self
                                .term_associations
                                .entry((*ps).clone())
                                .or_default()
                                .entry((*ns).clone())
                                .or_insert(0.0);
                            *entry = (*entry + 0.12).min(4.0);
                        }
                    }
                }
            }
        }

        self.last_query = Some(LastQueryState {
            query_id,
            raw_query: raw_query.trim().to_string(),
            stems: stems.clone(),
            timestamp: now,
            result_count,
            had_click: false,
        });

        for (doc_id, _) in &displayed {
            let qd = self
                .query_doc_stats
                .entry(signature.clone())
                .or_default()
                .entry(*doc_id)
                .or_default();
            qd.apply_decay(now);
            qd.impressions += 1.0;

            let dg = self.doc_stats.entry(*doc_id).or_default();
            dg.apply_decay(now);
            dg.impressions += 1.0;
        }

        self.recent_queries.push_back(QuerySnapshot {
            query_id,
            raw_query: raw_query.to_string(),
            signature,
            stems,
            timestamp: now,
            displayed,
            clicked_docs: HashSet::new(),
        });
        while self.recent_queries.len() > MAX_QUERY_SNAPSHOTS {
            self.recent_queries.pop_front();
        }

        if self.total_searches.is_multiple_of(200) {
            self.prune_stale(now);
        }
        query_id
    }

    /// Record a click (with non-negative finite dwell seconds) and train the online LTR model.
    pub fn record_click(
        &mut self,
        query_id: u64,
        doc_id: DocId,
        dwell_secs: f64,
        clicked_doc_key_stems: &[String],
    ) -> Result<FeedbackOutcome, String> {
        if !dwell_secs.is_finite() || dwell_secs < 0.0 {
            return Err("dwell_secs must be a finite non-negative number".to_string());
        }
        if query_id == 0 {
            return Err("invalid query_id 0".to_string());
        }

        let now = unix_now();
        let snap_pos = self
            .recent_queries
            .iter()
            .position(|q| q.query_id == query_id)
            .ok_or_else(|| format!("query_id {query_id} not found in recent history"))?;

        let (signature, stems, displayed, clicked_idx, clicked_features, already_clicked) = {
            let snap = &mut self.recent_queries[snap_pos];
            let (idx, feat) = snap
                .displayed
                .iter()
                .enumerate()
                .find(|(_, (id, _))| *id == doc_id)
                .map(|(idx, (_, feat))| (idx, *feat))
                .ok_or_else(|| format!("doc_id {doc_id} was not part of query_id {query_id}"))?;
            let dup = !snap.clicked_docs.insert(doc_id);
            (
                snap.signature.clone(),
                snap.stems.clone(),
                snap.displayed.clone(),
                idx,
                feat,
                dup,
            )
        };

        // Mark current session query as satisfied so subsequent searches aren't logged as reformulations.
        if let Some(ref mut last) = self.last_query
            && last.query_id == query_id
        {
            last.had_click = true;
        }

        // Deduplicate rapid repeated clicks on the exact same (query_id, doc_id).
        if already_clicked {
            let ctr = self
                .query_doc_stats
                .get(&signature)
                .and_then(|m| m.get(&doc_id))
                .map(|s| s.smoothed_ctr())
                .unwrap_or(0.12);
            return Ok(FeedbackOutcome {
                query_id,
                doc_id,
                pair_updates: 0,
                associations_updated: 0,
                new_query_doc_ctr: ctr,
                deduplicated: true,
            });
        }

        let dwell = dwell_secs.min(600.0);
        let confidence = if dwell <= 0.1 {
            1.0
        } else {
            (0.65 + (dwell / 15.0).min(1.35)).clamp(0.5, 2.0)
        };

        let new_ctr = {
            let qd = self
                .query_doc_stats
                .entry(signature.clone())
                .or_default()
                .entry(doc_id)
                .or_default();
            qd.apply_decay(now);
            qd.clicks += 1.0;
            if dwell > 0.0 {
                qd.dwell_sum_secs += dwell;
                qd.dwell_count += 1.0;
            }
            qd.smoothed_ctr()
        };
        {
            let dg = self.doc_stats.entry(doc_id).or_default();
            dg.apply_decay(now);
            dg.clicks += 1.0;
            if dwell > 0.0 {
                dg.dwell_sum_secs += dwell;
                dg.dwell_count += 1.0;
            }
        }

        let rank_1based = clicked_idx + 1;
        let rr = 1.0 / rank_1based as f64;
        self.total_clicks = self.total_clicks.saturating_add(1);
        self.click_rank_sum = self.click_rank_sum.saturating_add(rank_1based as u64);
        self.reciprocal_rank_sum += rr;
        self.recent_rr.push_back(rr);
        while self.recent_rr.len() > MAX_RECENT_RR {
            self.recent_rr.pop_front();
        }

        let mut pair_updates = 0usize;
        for (idx, (other_id, other_features)) in displayed.iter().enumerate() {
            if *other_id == doc_id {
                continue;
            }
            if idx < clicked_idx {
                let qd = self
                    .query_doc_stats
                    .entry(signature.clone())
                    .or_default()
                    .entry(*other_id)
                    .or_default();
                qd.apply_decay(now);
                qd.skips += 1.0;

                let dg = self.doc_stats.entry(*other_id).or_default();
                dg.apply_decay(now);
                dg.skips += 1.0;

                self.pairwise_sgd_step(&clicked_features, other_features, confidence * 1.25);
                pair_updates += 1;
            } else if idx <= clicked_idx + 2 {
                self.pairwise_sgd_step(&clicked_features, other_features, confidence * 0.35);
                pair_updates += 1;
            }
        }

        let mut associations_updated = 0usize;
        for qs in &stems {
            if is_generic_bridge_stem(qs) {
                continue;
            }
            let map = self.term_associations.entry(qs.clone()).or_default();
            for ds in clicked_doc_key_stems.iter().take(12) {
                if qs == ds || is_generic_bridge_stem(ds) {
                    continue;
                }
                let entry = map.entry(ds.clone()).or_insert(0.0);
                *entry = (*entry + 0.35 * confidence).min(8.0);
                associations_updated += 1;
            }
            if map.len() > MAX_ASSOC_EDGES_PER_TERM {
                let mut sorted: Vec<(String, f64)> = map.drain().collect();
                sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
                sorted.truncate(MAX_ASSOC_EDGES_PER_TERM);
                for (k, v) in sorted {
                    map.insert(k, v);
                }
            }
        }

        // Guard against corrupted or diverging updates without deleting crawled corpus.
        let _ = self.validate_or_rollback_weights();

        Ok(FeedbackOutcome {
            query_id,
            doc_id,
            pair_updates,
            associations_updated,
            new_query_doc_ctr: new_ctr,
            deduplicated: false,
        })
    }

    /// Record an explicit thumbs-up (`+1`) or thumbs-down (`-1`) rating for a result.
    pub fn record_rating(
        &mut self,
        query_id: Option<u64>,
        doc_id: DocId,
        rating: i32,
        doc_key_stems: &[String],
    ) -> FeedbackOutcome {
        let now = unix_now();
        let positive = rating >= 0;

        let dg = self.doc_stats.entry(doc_id).or_default();
        dg.apply_decay(now);
        if positive {
            dg.positive_votes += 1.0;
        } else {
            dg.negative_votes += 1.0;
        }
        self.total_ratings = self.total_ratings.saturating_add(1);

        let mut pair_updates = 0usize;
        let mut associations_updated = 0usize;
        let mut new_ctr = dg.smoothed_ctr();
        let qid = query_id.unwrap_or(0);

        if let Some(target_qid) = query_id
            && let Some(snapshot) = self
                .recent_queries
                .iter()
                .find(|q| q.query_id == target_qid)
                .cloned()
        {
            if positive
                && let Some(ref mut last) = self.last_query
                && last.query_id == target_qid
            {
                last.had_click = true;
            }
            let qd = self
                .query_doc_stats
                .entry(snapshot.signature.clone())
                .or_default()
                .entry(doc_id)
                .or_default();
            qd.apply_decay(now);
            if positive {
                qd.positive_votes += 1.0;
                qd.clicks += 0.5;
            } else {
                qd.negative_votes += 1.0;
                qd.skips += 1.0;
            }
            new_ctr = qd.smoothed_ctr();

            if let Some((_, rated_feat)) =
                snapshot.displayed.iter().find(|(id, _)| *id == doc_id)
            {
                for (other_id, other_feat) in &snapshot.displayed {
                    if *other_id == doc_id {
                        continue;
                    }
                    if positive {
                        self.pairwise_sgd_step(rated_feat, other_feat, 0.9);
                    } else {
                        self.pairwise_sgd_step(other_feat, rated_feat, 0.9);
                    }
                    pair_updates += 1;
                }
            }

            let delta = if positive { 0.45 } else { -0.35 };
            for qs in &snapshot.stems {
                if is_generic_bridge_stem(qs) {
                    continue;
                }
                for ds in doc_key_stems.iter().take(10) {
                    if qs == ds || is_generic_bridge_stem(ds) {
                        continue;
                    }
                    let entry = self
                        .term_associations
                        .entry(qs.clone())
                        .or_default()
                        .entry(ds.clone())
                        .or_insert(0.0);
                    *entry = (*entry + delta).clamp(0.0, 8.0);
                    associations_updated += 1;
                }
            }
            let _ = self.validate_or_rollback_weights();
        }

        FeedbackOutcome {
            query_id: qid,
            doc_id,
            pair_updates,
            associations_updated,
            new_query_doc_ctr: new_ctr,
            deduplicated: false,
        }
    }

    /// Detect corrupted or non-finite linear/recurrent parameters and restore conservative defaults.
    /// Returns `true` if a rollback occurred.
    pub fn validate_or_rollback_weights(&mut self) -> bool {
        let linear_bad = self
            .weights
            .iter()
            .any(|w| !w.is_finite() || w.abs() > 10.0)
            || self.weights[0] < 1.0;
        let rec_bad = !self.recurrent.is_healthy();
        let rolled = linear_bad || rec_bad;
        if linear_bad {
            self.weights = self.initial_weights;
        }
        if rec_bad {
            self.recurrent.reset();
        }
        rolled
    }

    fn pairwise_sgd_step(&mut self, winner: &RankFeatures, loser: &RankFeatures, scale: f64) {
        let mut diff = [0.0; NUM_FEATURES];
        let mut margin = 0.0;
        for i in 0..NUM_FEATURES {
            diff[i] = winner.0[i] - loser.0[i];
            margin += self.weights[i] * diff[i];
        }
        let prob_wrong = sigmoid(-margin);
        let eff_lr = self.learning_rate / (1.0 + self.total_ltr_updates as f64 * 0.002);
        let step = eff_lr * prob_wrong * scale;

        for i in 0..NUM_FEATURES {
            let reg = self.l2_reg * (self.weights[i] - self.initial_weights[i]);
            self.weights[i] += step * diff[i] - eff_lr * reg;
            // Enforce conservative relevance-preserving bounds so learned weights cannot invert BM25F.
            self.weights[i] = match i {
                0 => self.weights[i].clamp(1.5, 6.0),  // bm25f
                6 => self.weights[i].clamp(-0.5, 0.8), // doc_global_quality
                11 => self.weights[i].clamp(0.0, 0.9), // exploration_bonus
                _ => self.weights[i].clamp(-1.0, 4.5),
            };
        }
        self.recurrent
            .train_pair(&winner.0, &loser.0, eff_lr * scale * 0.35, self.l2_reg);
        self.total_ltr_updates = self.total_ltr_updates.saturating_add(1);
    }

    /// Decay and evict negligible entries to keep long-lived memory and disk state bounded.
    pub fn prune_stale(&mut self, now: u64) {
        self.query_doc_stats.retain(|_, inner| {
            inner.retain(|_, stat| {
                stat.apply_decay(now);
                !stat.is_negligible()
            });
            !inner.is_empty()
        });
        self.doc_stats.retain(|_, stat| {
            stat.apply_decay(now);
            !stat.is_negligible()
        });
        self.term_associations.retain(|_, edges| {
            edges.retain(|_, w| *w >= 0.05);
            !edges.is_empty()
        });
    }

    pub fn crawl_priorities(&self, doc_urls: &HashMap<DocId, String>) -> HashMap<String, f64> {
        let mut out = HashMap::new();
        for (&doc_id, stat) in &self.doc_stats {
            if let Some(url) = doc_urls.get(&doc_id) {
                let click_boost = (stat.clicks * 0.35).min(4.0);
                let quality_boost = (stat.quality_score() * 2.0).max(-0.5);
                let total = (click_boost + quality_boost).max(0.0);
                if total > 0.01 {
                    out.insert(url.clone(), total);
                }
            }
        }
        out
    }

    pub fn top_associations(&self, limit: usize) -> Vec<(String, String, f64)> {
        let mut list = Vec::new();
        for (src, targets) in &self.term_associations {
            for (dst, &w) in targets {
                if w > 0.1 {
                    list.push((src.clone(), dst.clone(), w));
                }
            }
        }
        list.sort_by(|a, b| b.2.total_cmp(&a.2));
        list.truncate(limit);
        list
    }
}

/// High-frequency, low-discriminative words excluded ONLY from reformulation/expansion bridges
/// (never stripped from BM25F indexing or matching).
pub fn is_generic_bridge_stem(stem: &str) -> bool {
    matches!(
        stem,
        "guide"
            | "tutori"
            | "tutorial"
            | "best"
            | "tip"
            | "review"
            | "exampl"
            | "overview"
            | "intro"
            | "introduction"
            | "list"
            | "top"
            | "free"
            | "onlin"
            | "new"
            | "vs"
            | "help"
            | "learn"
            | "info"
            | "doc"
            | "document"
            | "articl"
            | "page"
            | "site"
            | "web"
            | "app"
            | "tool"
            | "software"
            | "system"
            | "tech"
            | "technology"
            | "data"
            | "algorithm"
            | "model"
            | "make"
            | "use"
            | "get"
            | "full"
            | "simple"
            | "easy"
            | "modern"
            | "good"
            | "great"
            | "fast"
            | "code"
            | "cod"
            | "program"
            | "programm"
            | "project"
            | "source"
            | "open"
            | "download"
            | "version"
            | "official"
            | "explain"
    )
}

/// Strict discriminative Jaccard similarity gate for session query reformulation detection.
/// Rejects unrelated queries sharing only one generic or incidental word.
pub fn is_genuine_reformulation(prev_stems: &[String], next_stems: &[String]) -> bool {
    let a: HashSet<&str> = prev_stems
        .iter()
        .map(String::as_str)
        .filter(|s| !is_generic_bridge_stem(s))
        .collect();
    let b: HashSet<&str> = next_stems
        .iter()
        .map(String::as_str)
        .filter(|s| !is_generic_bridge_stem(s))
        .collect();
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let inter = a.intersection(&b).count();
    let union = a.union(&b).count();
    if inter == 0 || union == 0 {
        return false;
    }
    let max_len = a.len().max(b.len());
    let jaccard = inter as f64 / union as f64;
    if max_len >= 3 {
        inter >= 2 && jaccard >= 0.50
    } else {
        // For short 1-2 word queries, require genuine multi-word containment
        // (prevents "android browser" <-> "ios browser" from merging unrelated topics).
        inter >= 1 && jaccard >= 0.50 && a.len() != b.len()
    }
}

/// Separate strict detector for spelling corrections (e.g., "rust crwaler" -> "rust crawler").
pub fn is_genuine_spelling_correction(prev_raw: &str, next_raw: &str) -> bool {
    let p_toks: Vec<String> = prev_raw
        .split_whitespace()
        .map(|w| w.to_ascii_lowercase())
        .collect();
    let n_toks: Vec<String> = next_raw
        .split_whitespace()
        .map(|w| w.to_ascii_lowercase())
        .collect();
    if p_toks.is_empty() || p_toks.len() != n_toks.len() {
        return false;
    }
    let mut changed = 0usize;
    for (a, b) in p_toks.iter().zip(n_toks.iter()) {
        if a == b {
            continue;
        }
        changed += 1;
        let max_len = a.len().max(b.len());
        if max_len < 4 {
            return false;
        }
        let dist = levenshtein(a, b);
        let allowed = if max_len <= 5 { 1 } else { 2 };
        if dist > allowed {
            return false;
        }
    }
    if changed == 0 || changed > 1 {
        return false;
    }
    let p_joined = p_toks.join(" ");
    let n_joined = n_toks.join(" ");
    let max_total = p_joined.len().max(n_joined.len());
    if max_total < 5 {
        return false;
    }
    let sim = 1.0 - (levenshtein(&p_joined, &n_joined) as f64 / max_total as f64);
    sim >= 0.72
}

fn sigmoid(x: f64) -> f64 {
    let clamped = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-clamped).exp())
}

pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_learning_promotes_clicked_document() {
        let mut learner = LearningEngine::new();
        let mut f_top = RankFeatures([0.0; NUM_FEATURES]);
        f_top.0[0] = 0.85;
        f_top.0[5] = 0.12;

        let mut f_better = RankFeatures([0.0; NUM_FEATURES]);
        f_better.0[0] = 0.65;
        f_better.0[5] = 0.70;
        f_better.0[7] = 0.85;

        let initial_gap = learner.score(&f_better) - learner.score(&f_top);
        for _ in 0..8 {
            let qid = learner.record_search("rust crawler", vec![(1, f_top), (2, f_better)]);
            learner
                .record_click(qid, 2, 42.0, &["async".to_string(), "http".to_string()])
                .unwrap();
        }
        let after_gap = learner.score(&f_better) - learner.score(&f_top);
        assert!(after_gap > initial_gap);
        assert!(learner.weights[5] > learner.initial_weights[5]);
        assert!(learner.weights[7] > learner.initial_weights[7]);
        assert!(learner.mean_reciprocal_rank() > 0.0);
        assert!(!learner.expanded_terms("rust crawler", 3).is_empty());
    }

    #[test]
    fn rejects_invalid_dwell_and_deduplicates_same_query_click() {
        let mut learner = LearningEngine::new();
        let qid = learner.record_search("rust", vec![(1, RankFeatures([0.0; NUM_FEATURES]))]);
        assert!(learner.record_click(qid, 1, -5.0, &[]).is_err());
        assert!(learner.record_click(qid, 1, f64::INFINITY, &[]).is_err());
        assert!(learner.record_click(qid, 1, f64::NAN, &[]).is_err());

        let first = learner.record_click(qid, 1, 20.0, &[]).unwrap();
        assert!(!first.deduplicated);
        let second = learner.record_click(qid, 1, 20.0, &[]).unwrap();
        assert!(second.deduplicated);
        assert_eq!(learner.total_clicks, 1);
    }

    #[test]
    fn ignores_zero_hit_typos_and_satisfied_reformulations() {
        let mut learner = LearningEngine::new();
        let q1 = learner.record_search("rust ranking", vec![(1, RankFeatures([0.0; NUM_FEATURES]))]);
        learner.record_click(q1, 1, 30.0, &[]).unwrap();
        // Zero-hit typo after satisfied search must NOT become a reformulation.
        let _ = learner.record_search("cralwer", vec![]);
        assert!(learner.reformulations.is_empty());

        // Zero-stem stop-word-only query returns 0 and is not counted.
        assert_eq!(learner.record_search("the and of", vec![]), 0);
    }
}
