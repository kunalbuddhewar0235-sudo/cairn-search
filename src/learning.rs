//! Online self-improvement engine for Cairn.
//!
//! Cairn improves the more you use it through five coupled pure-Rust mechanisms:
//! 1. **Time-decayed Bayesian CTR & dwell-time tracking** per `(query_signature, doc_id)` and globally.
//! 2. **Pairwise online Learning-to-Rank (RankNet-style logistic SGD)** updating a 12-feature
//!    weight vector whenever a user clicks a result, skips higher-ranked results, or rates a doc.
//! 3. **Query-to-document term-association graph** powering transparent soft query expansion.
//! 4. **Session reformulation learning** discovering bridge terms between consecutive queries.
//! 5. **Adaptive crawl prioritization** feeding learned quality signals back into the web crawler.

use std::collections::{HashMap, VecDeque};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::index::DocId;
use crate::text::{query_signature, unique_stems};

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

/// Conservative starting weights before any user interaction occurs.
pub const INITIAL_WEIGHTS: [f64; NUM_FEATURES] = [
    2.60, // bm25f
    1.15, // phrase_proximity
    0.95, // title_coverage
    0.65, // anchor_match
    0.55, // pagerank
    1.60, // query_doc_ctr
    0.75, // doc_global_quality
    0.80, // dwell_quality
    0.20, // recency_freshness
    0.90, // semantic_boost
    0.25, // url_depth_score
    0.35, // exploration_bonus
];

const DECAY_HALF_LIFE_SECS: f64 = 30.0 * 86_400.0;
const SESSION_REFORMULATION_WINDOW_SECS: u64 = 300;
const MAX_QUERY_SNAPSHOTS: usize = 512;
const MAX_REFORMULATIONS: usize = 256;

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
        // Saturates smoothly around 30+ seconds of engaged reading.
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
}

/// Recorded click feedback summary.
#[derive(Debug, Clone)]
pub struct FeedbackOutcome {
    pub query_id: u64,
    pub doc_id: DocId,
    pub pair_updates: usize,
    pub associations_updated: usize,
    pub new_query_doc_ctr: f64,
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
    /// `query_signature -> (doc_id -> FeedbackStat)`
    pub query_doc_stats: HashMap<String, HashMap<DocId, FeedbackStat>>,
    /// `doc_id -> FeedbackStat` across all queries
    pub doc_stats: HashMap<DocId, FeedbackStat>,
    /// `query_stem -> (associated_stem -> weight)`
    pub term_associations: HashMap<String, HashMap<String, f64>>,
    /// `(from_query, to_query, count)` reformulation transitions
    pub reformulations: HashMap<(String, String), u32>,
    /// Recent issued queries (ephemeral, used to link clicks & reformulations)
    pub recent_queries: VecDeque<QuerySnapshot>,
    /// Last query seen for session reformulation detection
    pub last_query: Option<(String, Vec<String>, u64)>,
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
            query_doc_stats: HashMap::new(),
            doc_stats: HashMap::new(),
            term_associations: HashMap::new(),
            reformulations: HashMap::new(),
            recent_queries: VecDeque::new(),
            last_query: None,
        }
    }

    /// Reset all learned weights and feedback signals while keeping the engine usable.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Suggest learned expansion terms for `query` from the term-association graph.
    /// Requires stronger evidence for multi-term queries so one common term cannot hijack intent.
    pub fn expanded_terms(&self, query: &str, max_terms: usize) -> Vec<(String, f64)> {
        let stems = unique_stems(query);
        if stems.is_empty() {
            return Vec::new();
        }
        let mut scores: HashMap<String, (f64, usize)> = HashMap::new();
        for stem in &stems {
            if let Some(edges) = self.term_associations.get(stem) {
                for (target, &w) in edges {
                    if !stems.contains(target) && w > 0.25 {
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
                let norm = raw / (raw + 5.0);
                (t, (norm * coverage * 0.28).min(0.22))
            })
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        pairs.truncate(max_terms);
        pairs
    }

    /// Return learned related queries discovered from user reformulations.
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
        candidates.sort_by(|a, b| b.1.cmp(&a.1));
        candidates.truncate(limit);
        candidates.into_iter().map(|(q, _)| q).collect()
    }

    /// Compute the adaptive learning features for a candidate document.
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
        // Keep global quality gentler than query-specific CTR so one favorite page
        // doesn't dominate unrelated queries.
        let doc_global_quality = dg.map(|s| s.quality_score() * 0.45).unwrap_or(0.0);
        let dwell_quality = qd
            .map(|s| s.dwell_quality())
            .filter(|&v| v > 0.0)
            .or_else(|| dg.map(|s| s.dwell_quality() * 0.18))
            .unwrap_or(0.0);

        let age_days = now.saturating_sub(fetched_at) as f64 / 86_400.0;
        let recency_freshness = (-age_days / 45.0).exp().clamp(0.0, 1.0);

        // Learned semantic affinity averaged across query stems (requires broad query agreement).
        let mut query_match_sum = 0.0;
        for qs in query_stems {
            let mut per_stem = 0.0;
            if let Some(edges) = self.term_associations.get(qs) {
                for ds in doc_key_stems {
                    if let Some(&w) = edges.get(ds) {
                        per_stem += w;
                    }
                }
            }
            if per_stem > 0.0 {
                query_match_sum += per_stem / (per_stem + 4.0);
            }
        }
        let semantic_boost = if !query_stems.is_empty() {
            let coverage = query_match_sum / query_stems.len() as f64;
            // Dampen single-stem partial bleed when multi-term query shares only one generic word.
            let agreeing = query_stems
                .iter()
                .filter(|qs| {
                    self.term_associations
                        .get(*qs)
                        .is_some_and(|edges| doc_key_stems.iter().any(|ds| edges.contains_key(ds)))
                })
                .count();
            if query_stems.len() >= 2 && agreeing < query_stems.len() {
                (coverage * 0.25).clamp(0.0, 1.0)
            } else {
                coverage.clamp(0.0, 1.0)
            }
        } else {
            0.0
        };

        // Decayed UCB1-inspired curiosity bonus so under-seen documents still get a chance
        let imps = qd.map(|s| s.impressions).unwrap_or(0.0);
        let q_total_imps: f64 = self
            .query_doc_stats
            .get(signature)
            .map(|m| m.values().map(|s| s.impressions).sum())
            .unwrap_or(0.0);
        let exploration_bonus = if q_total_imps > 1.0 {
            ((q_total_imps.ln_1p() / (imps + 1.0)).sqrt() * 0.25).clamp(0.0, 1.0)
        } else {
            0.25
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

    /// Score a feature vector with the current learned LTR weight vector.
    pub fn score(&self, features: &RankFeatures) -> f64 {
        features.dot(&self.weights)
    }

    /// Record impressions for a served search result list and detect query reformulations.
    pub fn record_search(
        &mut self,
        raw_query: &str,
        displayed: Vec<(DocId, RankFeatures)>,
    ) -> u64 {
        let now = unix_now();
        let query_id = self.next_query_id;
        self.next_query_id = self.next_query_id.saturating_add(1);
        self.total_searches = self.total_searches.saturating_add(1);

        let signature = query_signature(raw_query);
        let stems = unique_stems(raw_query);

        // Record query reformulation if issued shortly after a different query.
        if let Some((prev_raw, prev_stems, prev_ts)) = self.last_query.take() {
            let prev_sig = query_signature(&prev_raw);
            if now.saturating_sub(prev_ts) <= SESSION_REFORMULATION_WINDOW_SECS
                && prev_sig != signature
                && !prev_stems.is_empty()
                && !stems.is_empty()
            {
                let key = (prev_raw.trim().to_string(), raw_query.trim().to_string());
                if self.reformulations.len() < MAX_REFORMULATIONS
                    || self.reformulations.contains_key(&key)
                {
                    *self.reformulations.entry(key).or_insert(0) += 1;
                }
                // Bridge old query terms toward refined query terms (gentle initial weight).
                for ps in &prev_stems {
                    for ns in &stems {
                        if ps != ns {
                            let entry = self
                                .term_associations
                                .entry(ps.clone())
                                .or_default()
                                .entry(ns.clone())
                                .or_insert(0.0);
                            *entry = (*entry + 0.25).min(8.0);
                        }
                    }
                }
            }
        }
        self.last_query = Some((raw_query.trim().to_string(), stems.clone(), now));

        // Update time-decayed impression counts for displayed docs.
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
        });
        while self.recent_queries.len() > MAX_QUERY_SNAPSHOTS {
            self.recent_queries.pop_front();
        }
        query_id
    }

    /// Record a click (with optional dwell duration) and train the online LTR model.
    pub fn record_click(
        &mut self,
        query_id: u64,
        doc_id: DocId,
        dwell_secs: f64,
        clicked_doc_key_stems: &[String],
    ) -> Result<FeedbackOutcome, String> {
        let now = unix_now();
        let snapshot = self
            .recent_queries
            .iter()
            .find(|q| q.query_id == query_id)
            .cloned()
            .ok_or_else(|| format!("query_id {query_id} not found in recent history"))?;

        let (clicked_idx, clicked_features) = snapshot
            .displayed
            .iter()
            .enumerate()
            .find(|(_, (id, _))| *id == doc_id)
            .map(|(idx, (_, feat))| (idx, *feat))
            .ok_or_else(|| format!("doc_id {doc_id} was not part of query_id {query_id}"))?;

        let dwell = dwell_secs.clamp(0.0, 600.0);
        // Stronger learning confidence when user stays and reads the clicked page.
        let confidence = if dwell <= 0.1 {
            1.0
        } else {
            (0.65 + (dwell / 15.0).min(1.35)).clamp(0.5, 2.0)
        };

        let new_ctr = {
            let qd = self
                .query_doc_stats
                .entry(snapshot.signature.clone())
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
        self.total_clicks = self.total_clicks.saturating_add(1);

        // Implicit negative feedback on skipped higher-ranked results + pairwise SGD updates.
        let mut pair_updates = 0usize;
        for (idx, (other_id, other_features)) in snapshot.displayed.iter().enumerate() {
            if *other_id == doc_id {
                continue;
            }
            if idx < clicked_idx {
                let qd = self
                    .query_doc_stats
                    .entry(snapshot.signature.clone())
                    .or_default()
                    .entry(*other_id)
                    .or_default();
                qd.apply_decay(now);
                qd.skips += 1.0;

                let dg = self.doc_stats.entry(*other_id).or_default();
                dg.apply_decay(now);
                dg.skips += 1.0;

                // Strong pairwise update: clicked result beat a higher-ranked skipped result.
                self.pairwise_sgd_step(&clicked_features, other_features, confidence * 1.25);
                pair_updates += 1;
            } else if idx <= clicked_idx + 2 {
                // Mild reinforcement against immediately lower-ranked alternatives.
                self.pairwise_sgd_step(&clicked_features, other_features, confidence * 0.35);
                pair_updates += 1;
            }
        }

        // Strengthen term associations from query stems to clicked document key terms.
        let mut associations_updated = 0usize;
        for qs in &snapshot.stems {
            for ds in clicked_doc_key_stems.iter().take(12) {
                if qs == ds {
                    continue;
                }
                let entry = self
                    .term_associations
                    .entry(qs.clone())
                    .or_default()
                    .entry(ds.clone())
                    .or_insert(0.0);
                *entry = (*entry + 0.45 * confidence).min(10.0);
                associations_updated += 1;
            }
        }

        Ok(FeedbackOutcome {
            query_id,
            doc_id,
            pair_updates,
            associations_updated,
            new_query_doc_ctr: new_ctr,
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

        if let Some(target_qid) = query_id {
            if let Some(snapshot) = self
                .recent_queries
                .iter()
                .find(|q| q.query_id == target_qid)
                .cloned()
            {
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

                let delta = if positive { 0.65 } else { -0.35 };
                for qs in &snapshot.stems {
                    for ds in doc_key_stems.iter().take(10) {
                        if qs == ds {
                            continue;
                        }
                        let entry = self
                            .term_associations
                            .entry(qs.clone())
                            .or_default()
                            .entry(ds.clone())
                            .or_insert(0.0);
                        *entry = (*entry + delta).clamp(0.0, 10.0);
                        associations_updated += 1;
                    }
                }
            }
        }

        FeedbackOutcome {
            query_id: qid,
            doc_id,
            pair_updates,
            associations_updated,
            new_query_doc_ctr: new_ctr,
        }
    }

    /// L2-regularized pairwise logistic gradient step (`winner > loser`).
    fn pairwise_sgd_step(&mut self, winner: &RankFeatures, loser: &RankFeatures, scale: f64) {
        let mut diff = [0.0; NUM_FEATURES];
        let mut margin = 0.0;
        for i in 0..NUM_FEATURES {
            diff[i] = winner.0[i] - loser.0[i];
            margin += self.weights[i] * diff[i];
        }
        let prob_wrong = sigmoid(-margin);
        // Mildly dampen learning rate over thousands of updates while keeping continuous adaptation.
        let eff_lr = self.learning_rate / (1.0 + self.total_ltr_updates as f64 * 0.002);
        let step = eff_lr * prob_wrong * scale;

        for i in 0..NUM_FEATURES {
            let reg = self.l2_reg * (self.weights[i] - self.initial_weights[i]);
            self.weights[i] += step * diff[i] - eff_lr * reg;
            // Keep interpretable, safe bounds so noisy feedback never collapses ranking.
            self.weights[i] = match i {
                0 => self.weights[i].clamp(0.5, 6.0),     // bm25f stays positive anchor
                11 => self.weights[i].clamp(0.0, 1.5),    // exploration bonus stays non-negative
                _ => self.weights[i].clamp(-1.5, 5.5),
            };
        }
        self.total_ltr_updates = self.total_ltr_updates.saturating_add(1);
    }

    /// Produce adaptive crawl frontier priority boosts based on learned page quality & clicks.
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

    /// Return the strongest learned term associations for introspection.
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
        f_top.0[0] = 0.85; // high bm25f
        f_top.0[5] = 0.12; // low ctr

        let mut f_better = RankFeatures([0.0; NUM_FEATURES]);
        f_better.0[0] = 0.65; // lower bm25f
        f_better.0[5] = 0.70; // high ctr
        f_better.0[7] = 0.85; // high dwell quality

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
        assert!(!learner.expanded_terms("rust crawler", 3).is_empty());
    }
}
