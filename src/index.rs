//! Multi-field inverted index with BM25F scoring, positional phrase/proximity
//! boosting, anchor-text aggregation, PageRank link authority, and spell correction.

use std::collections::{HashMap, HashSet};

use crate::crawler::CrawledPage;
use crate::text::{levenshtein, tokenize, unique_stems};
use crate::url::{url_searchable_text, ParsedUrl};

pub type DocId = u32;

/// Stored metadata and link structure for an indexed web document.
#[derive(Debug, Clone)]
pub struct Document {
    pub id: DocId,
    pub url: String,
    pub title: String,
    pub description: String,
    pub headings: String,
    pub body: String,
    pub incoming_anchors: Vec<String>,
    pub outgoing_urls: Vec<String>,
    pub content_hash: u64,
    pub fetched_at: u64,
    pub status: u16,
    pub depth: usize,
    pub pagerank: f64,
    pub url_depth: usize,
    // Field lengths (in indexed tokens)
    pub title_len: u32,
    pub headings_len: u32,
    pub anchor_len: u32,
    pub url_len: u32,
    pub body_len: u32,
}

/// Positional posting entry for a single `(term, doc_id)` occurrence.
#[derive(Debug, Clone, Default)]
pub struct Posting {
    pub doc_id: DocId,
    pub tf_title: u16,
    pub tf_headings: u16,
    pub tf_anchor: u16,
    pub tf_url: u16,
    pub tf_body: u16,
    pub title_positions: Vec<u16>,
    pub body_positions: Vec<u16>,
}

/// Base retrieval signals computed from the index prior to learned ranking.
#[derive(Debug, Clone)]
pub struct CandidateMatch {
    pub doc_id: DocId,
    pub bm25f: f64,
    pub phrase_proximity: f64,
    pub title_coverage: f64,
    pub anchor_match: f64,
    pub pagerank_norm: f64,
    pub url_depth_score: f64,
    pub matched_terms: usize,
    pub expanded_hits: usize,
}

#[derive(Debug, Clone, Default)]
pub struct AvgFieldLens {
    pub title: f64,
    pub headings: f64,
    pub anchor: f64,
    pub url: f64,
    pub body: f64,
}

/// In-memory searchable index backing Cairn.
#[derive(Debug, Clone, Default)]
pub struct SearchIndex {
    pub next_doc_id: DocId,
    pub docs: HashMap<DocId, Document>,
    pub url_to_id: HashMap<String, DocId>,
    /// stem -> sorted postings (kept sorted or deduplicated per doc_id)
    pub postings: HashMap<String, HashMap<DocId, Posting>>,
    /// raw lowercase token -> corpus document frequency (for spelling suggestions)
    pub vocab: HashMap<String, u32>,
    /// doc_id -> list of stems from title & headings (used by query-expansion learning)
    pub doc_key_stems: HashMap<DocId, Vec<String>>,
    pub avg_lens: AvgFieldLens,
}

impl SearchIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn doc_count(&self) -> usize {
        self.docs.len()
    }

    pub fn term_count(&self) -> usize {
        self.postings.len()
    }

    /// Insert or update a crawled page in the index.
    pub fn upsert_page(&mut self, page: &CrawledPage) -> DocId {
        let doc_id = if let Some(&existing) = self.url_to_id.get(&page.url) {
            self.remove_doc_postings(existing);
            existing
        } else {
            let id = self.next_doc_id;
            self.next_doc_id = self.next_doc_id.saturating_add(1);
            self.url_to_id.insert(page.url.clone(), id);
            id
        };

        let url_depth = ParsedUrl::parse(&page.url)
            .map(|u| u.path_depth())
            .unwrap_or(0);

        let outgoing_urls: Vec<String> = page
            .links
            .iter()
            .filter(|l| !l.nofollow)
            .map(|l| l.url.clone())
            .collect();

        let doc = Document {
            id: doc_id,
            url: page.url.clone(),
            title: page.title.clone(),
            description: page.description.clone(),
            headings: page.headings.clone(),
            body: page.body.clone(),
            incoming_anchors: Vec::new(),
            outgoing_urls,
            content_hash: page.content_hash,
            fetched_at: page.fetched_at,
            status: page.status,
            depth: page.depth,
            pagerank: 1.0,
            url_depth,
            title_len: 0,
            headings_len: 0,
            anchor_len: 0,
            url_len: 0,
            body_len: 0,
        };

        self.docs.insert(doc_id, doc);
        self.index_document_fields(doc_id);
        doc_id
    }

    /// Restore a document directly (used when loading persisted snapshots).
    pub fn insert_raw_document(&mut self, doc: Document) {
        let id = doc.id;
        if id >= self.next_doc_id {
            self.next_doc_id = id.saturating_add(1);
        }
        self.url_to_id.insert(doc.url.clone(), id);
        self.docs.insert(id, doc);
        self.index_document_fields(id);
    }

    /// Attach anchor texts discovered during crawling and recompute PageRank + field stats.
    pub fn finalize_graph(&mut self, extra_anchors: &[(String, String)]) {
        // Clear previously aggregated incoming anchors so repeated calls remain idempotent.
        for doc in self.docs.values_mut() {
            doc.incoming_anchors.clear();
        }
        for (target_url, anchor_text) in extra_anchors {
            if anchor_text.trim().is_empty() {
                continue;
            }
            if let Some(&target_id) = self.url_to_id.get(target_url) {
                if let Some(doc) = self.docs.get_mut(&target_id) {
                    if doc.incoming_anchors.len() < 64 {
                        doc.incoming_anchors.push(anchor_text.clone());
                    }
                }
            }
        }

        // Re-index all fields cleanly so anchor postings and vocab counts stay exact.
        let ids: Vec<DocId> = self.docs.keys().copied().collect();
        self.postings.clear();
        self.vocab.clear();
        self.doc_key_stems.clear();
        for id in ids {
            self.index_document_fields(id);
        }

        self.compute_avg_lens();
        self.compute_pagerank(40, 0.85, 1e-6);
    }

    /// Recompute postings and stats after loading raw documents from disk.
    pub fn rebuild_all(&mut self) {
        let ids: Vec<DocId> = self.docs.keys().copied().collect();
        self.postings.clear();
        self.vocab.clear();
        self.doc_key_stems.clear();
        self.url_to_id.clear();
        for id in ids {
            if let Some(doc) = self.docs.get(&id) {
                self.url_to_id.insert(doc.url.clone(), id);
            }
            self.index_document_fields(id);
        }
        self.compute_avg_lens();
        self.compute_pagerank(40, 0.85, 1e-6);
    }

    fn remove_doc_postings(&mut self, doc_id: DocId) {
        self.postings.retain(|_, map| {
            map.remove(&doc_id);
            !map.is_empty()
        });
        self.doc_key_stems.remove(&doc_id);
    }

    fn index_document_fields(&mut self, doc_id: DocId) {
        let Some(doc) = self.docs.get(&doc_id).cloned() else {
            return;
        };

        let title_toks = tokenize(&doc.title);
        let heading_toks = tokenize(&doc.headings);
        let anchor_joined = doc.incoming_anchors.join(" ");
        let anchor_toks = tokenize(&anchor_joined);
        let url_toks = tokenize(&url_searchable_text(&doc.url));
        let body_toks = tokenize(&doc.body);

        let mut seen_raw = HashSet::new();
        let mut key_stems_seen = HashSet::new();
        let mut key_stems = Vec::new();

        let mut add_posting = |stem: &str, doc_id: DocId, f: &dyn Fn(&mut Posting)| {
            let entry = self
                .postings
                .entry(stem.to_string())
                .or_default()
                .entry(doc_id)
                .or_insert_with(|| Posting {
                    doc_id,
                    ..Posting::default()
                });
            f(entry);
        };

        for tok in &title_toks {
            seen_raw.insert(tok.raw.clone());
            if key_stems_seen.insert(tok.stem.clone()) {
                key_stems.push(tok.stem.clone());
            }
            let pos = tok.position.min(u16::MAX as usize) as u16;
            add_posting(&tok.stem, doc_id, &|p| {
                p.tf_title = p.tf_title.saturating_add(1);
                if p.title_positions.len() < 32 {
                    p.title_positions.push(pos);
                }
            });
        }
        for tok in &heading_toks {
            seen_raw.insert(tok.raw.clone());
            if key_stems_seen.insert(tok.stem.clone()) {
                key_stems.push(tok.stem.clone());
            }
            add_posting(&tok.stem, doc_id, &|p| {
                p.tf_headings = p.tf_headings.saturating_add(1);
            });
        }
        for tok in &anchor_toks {
            seen_raw.insert(tok.raw.clone());
            add_posting(&tok.stem, doc_id, &|p| {
                p.tf_anchor = p.tf_anchor.saturating_add(1);
            });
        }
        for tok in &url_toks {
            seen_raw.insert(tok.raw.clone());
            add_posting(&tok.stem, doc_id, &|p| {
                p.tf_url = p.tf_url.saturating_add(1);
            });
        }
        for tok in &body_toks {
            seen_raw.insert(tok.raw.clone());
            let pos = tok.position.min(u16::MAX as usize) as u16;
            add_posting(&tok.stem, doc_id, &|p| {
                p.tf_body = p.tf_body.saturating_add(1);
                if p.body_positions.len() < 64 {
                    p.body_positions.push(pos);
                }
            });
        }

        for raw in seen_raw {
            *self.vocab.entry(raw).or_insert(0) += 1;
        }
        key_stems.truncate(24);
        self.doc_key_stems.insert(doc_id, key_stems);

        if let Some(d) = self.docs.get_mut(&doc_id) {
            d.title_len = title_toks.len() as u32;
            d.headings_len = heading_toks.len() as u32;
            d.anchor_len = anchor_toks.len() as u32;
            d.url_len = url_toks.len() as u32;
            d.body_len = body_toks.len() as u32;
        }
    }

    pub fn compute_avg_lens(&mut self) {
        let n = self.docs.len() as f64;
        if n == 0.0 {
            self.avg_lens = AvgFieldLens::default();
            return;
        }
        let (mut t, mut h, mut a, mut u, mut b) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for d in self.docs.values() {
            t += d.title_len as f64;
            h += d.headings_len as f64;
            a += d.anchor_len as f64;
            u += d.url_len as f64;
            b += d.body_len as f64;
        }
        self.avg_lens = AvgFieldLens {
            title: (t / n).max(1.0),
            headings: (h / n).max(1.0),
            anchor: (a / n).max(1.0),
            url: (u / n).max(1.0),
            body: (b / n).max(1.0),
        };
    }

    /// Compute PageRank over the crawled hyperlink graph using power iteration.
    pub fn compute_pagerank(&mut self, max_iters: usize, damping: f64, tol: f64) {
        let ids: Vec<DocId> = self.docs.keys().copied().collect();
        let n = ids.len();
        if n == 0 {
            return;
        }

        let mut id_to_idx = HashMap::with_capacity(n);
        for (idx, &id) in ids.iter().enumerate() {
            id_to_idx.insert(id, idx);
        }

        let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx, &id) in ids.iter().enumerate() {
            if let Some(doc) = self.docs.get(&id) {
                let mut seen_targets = HashSet::new();
                for target_url in &doc.outgoing_urls {
                    if let Some(&target_id) = self.url_to_id.get(target_url) {
                        if target_id != id {
                            if let Some(&t_idx) = id_to_idx.get(&target_id) {
                                if seen_targets.insert(t_idx) {
                                    outgoing[idx].push(t_idx);
                                }
                            }
                        }
                    }
                }
            }
        }

        let inv_n = 1.0 / n as f64;
        let mut rank = vec![inv_n; n];
        let mut next = vec![0.0; n];

        for _ in 0..max_iters {
            let mut dangling_sum = 0.0;
            for (i, out) in outgoing.iter().enumerate() {
                if out.is_empty() {
                    dangling_sum += rank[i];
                }
            }

            let base = (1.0 - damping) * inv_n + damping * dangling_sum * inv_n;
            next.fill(base);

            for (i, out) in outgoing.iter().enumerate() {
                if !out.is_empty() {
                    let share = damping * rank[i] / out.len() as f64;
                    for &t_idx in out {
                        next[t_idx] += share;
                    }
                }
            }

            let l1: f64 = rank
                .iter()
                .zip(next.iter())
                .map(|(a, b)| (a - b).abs())
                .sum();
            std::mem::swap(&mut rank, &mut next);
            if l1 < tol {
                break;
            }
        }

        // Normalize average PageRank around 1.0 for human-friendly display.
        for (idx, &id) in ids.iter().enumerate() {
            if let Some(doc) = self.docs.get_mut(&id) {
                doc.pagerank = rank[idx] * n as f64;
            }
        }
    }

    /// Retrieve candidate documents matching query stems (plus optional learned expansions).
    pub fn retrieve_candidates(
        &self,
        query: &str,
        expanded_stems: &[(String, f64)],
    ) -> Vec<CandidateMatch> {
        let q_stems = unique_stems(query);
        if q_stems.is_empty() || self.docs.is_empty() {
            return Vec::new();
        }

        let n_docs = self.docs.len() as f64;
        let k1 = 1.2_f64;
        let w_title = 4.2_f64;
        let w_headings = 2.6_f64;
        let w_anchor = 2.2_f64;
        let w_url = 1.8_f64;
        let w_body = 1.0_f64;

        let mut max_pr = 1.0_f64;
        for d in self.docs.values() {
            if d.pagerank > max_pr {
                max_pr = d.pagerank;
            }
        }

        #[derive(Default)]
        struct Acc {
            bm25f: f64,
            title_hits: usize,
            anchor_hits: usize,
            matched_terms: usize,
            expanded_hits: usize,
            title_pos_sets: Vec<Vec<u16>>,
            body_pos_sets: Vec<Vec<u16>>,
        }

        let mut accs: HashMap<DocId, Acc> = HashMap::new();

        // Direct query terms
        for stem in &q_stems {
            let Some(doc_map) = self.postings.get(stem) else {
                continue;
            };
            let df = doc_map.len() as f64;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.05);

            for (&doc_id, posting) in doc_map {
                let Some(doc) = self.docs.get(&doc_id) else {
                    continue;
                };
                let pseudo_tf = bm25f_pseudo_tf(posting, doc, &self.avg_lens, w_title, w_headings, w_anchor, w_url, w_body);
                let term_score = idf * ((pseudo_tf * (k1 + 1.0)) / (pseudo_tf + k1));

                let acc = accs.entry(doc_id).or_default();
                acc.bm25f += term_score;
                acc.matched_terms += 1;
                if posting.tf_title > 0 {
                    acc.title_hits += 1;
                }
                if posting.tf_anchor > 0 {
                    acc.anchor_hits += 1;
                }
                if !posting.title_positions.is_empty() {
                    acc.title_pos_sets.push(posting.title_positions.clone());
                }
                if !posting.body_positions.is_empty() {
                    acc.body_pos_sets.push(posting.body_positions.clone());
                }
            }
        }

        // Learned query-expansion terms (soft boost, capped below primary terms)
        let q_set: HashSet<&str> = q_stems.iter().map(|s| s.as_str()).collect();
        for (exp_stem, weight) in expanded_stems {
            if q_set.contains(exp_stem.as_str()) || *weight <= 0.01 {
                continue;
            }
            let Some(doc_map) = self.postings.get(exp_stem) else {
                continue;
            };
            let df = doc_map.len() as f64;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.05);
            let boost = (*weight).clamp(0.0, 0.45);

            for (&doc_id, posting) in doc_map {
                let Some(doc) = self.docs.get(&doc_id) else {
                    continue;
                };
                let pseudo_tf = bm25f_pseudo_tf(posting, doc, &self.avg_lens, w_title, w_headings, w_anchor, w_url, w_body);
                let term_score = boost * idf * ((pseudo_tf * (k1 + 1.0)) / (pseudo_tf + k1));
                let acc = accs.entry(doc_id).or_default();
                acc.bm25f += term_score;
                acc.expanded_hits += 1;
            }
        }

        let q_len = q_stems.len() as f64;
        let mut results = Vec::with_capacity(accs.len());
        for (doc_id, acc) in accs {
            let Some(doc) = self.docs.get(&doc_id) else {
                continue;
            };
            let prox_title = proximity_score(&acc.title_pos_sets);
            let prox_body = proximity_score(&acc.body_pos_sets);
            let phrase_proximity = (prox_title * 1.2 + prox_body * 0.7).min(1.5);
            let title_coverage = acc.title_hits as f64 / q_len;
            let anchor_match = acc.anchor_hits as f64 / q_len;
            let pagerank_norm = (doc.pagerank.max(0.0).ln_1p() / max_pr.ln_1p().max(1e-6)).clamp(0.0, 1.0);
            let url_depth_score = 1.0 / (1.0 + doc.url_depth as f64 * 0.35);

            // Normalize BM25F smoothly into roughly [0, 1.5] so LTR weights remain well-scaled.
            let bm25f_norm = acc.bm25f / (acc.bm25f + 2.8);

            results.push(CandidateMatch {
                doc_id,
                bm25f: bm25f_norm,
                phrase_proximity,
                title_coverage,
                anchor_match,
                pagerank_norm,
                url_depth_score,
                matched_terms: acc.matched_terms,
                expanded_hits: acc.expanded_hits,
            });
        }
        results
    }

    /// Suggest a spelling correction from the crawled corpus vocabulary.
    pub fn suggest_spelling(&self, raw_word: &str) -> Option<String> {
        let target = raw_word.trim().to_ascii_lowercase();
        if target.len() < 3 || self.vocab.contains_key(&target) {
            return None;
        }
        let max_dist = if target.len() <= 4 { 1 } else { 2 };
        let mut best: Option<(&str, usize, u32)> = None;
        for (word, &freq) in &self.vocab {
            let len_diff = target.len().abs_diff(word.len());
            if len_diff > max_dist {
                continue;
            }
            let d = levenshtein(&target, word);
            if d > 0 && d <= max_dist {
                match best {
                    None => best = Some((word.as_str(), d, freq)),
                    Some((_, bd, bf)) => {
                        if d < bd || (d == bd && freq > bf) {
                            best = Some((word.as_str(), d, freq));
                        }
                    }
                }
            }
        }
        best.map(|(w, _, _)| w.to_string())
    }

    /// Top documents ordered by PageRank score.
    pub fn top_pagerank(&self, limit: usize) -> Vec<&Document> {
        let mut docs: Vec<&Document> = self.docs.values().collect();
        docs.sort_by(|a, b| b.pagerank.total_cmp(&a.pagerank));
        docs.truncate(limit);
        docs
    }
}

#[allow(clippy::too_many_arguments)]
fn bm25f_pseudo_tf(
    p: &Posting,
    doc: &Document,
    avg: &AvgFieldLens,
    w_title: f64,
    w_headings: f64,
    w_anchor: f64,
    w_url: f64,
    w_body: f64,
) -> f64 {
    let norm = |tf: f64, len: f64, avg_len: f64, b: f64| -> f64 {
        if tf <= 0.0 {
            0.0
        } else {
            tf / ((1.0 - b) + b * (len / avg_len.max(1.0)))
        }
    };
    w_title * norm(p.tf_title as f64, doc.title_len as f64, avg.title, 0.5)
        + w_headings * norm(p.tf_headings as f64, doc.headings_len as f64, avg.headings, 0.55)
        + w_anchor * norm(p.tf_anchor as f64, doc.anchor_len as f64, avg.anchor, 0.5)
        + w_url * norm(p.tf_url as f64, doc.url_len as f64, avg.url, 0.35)
        + w_body * norm(p.tf_body as f64, doc.body_len as f64, avg.body, 0.75)
}

/// Score closeness and ordering across positional lists for distinct query terms.
fn proximity_score(pos_sets: &[Vec<u16>]) -> f64 {
    if pos_sets.len() < 2 {
        return 0.0;
    }
    let mut pair_scores = 0.0;
    let mut pairs = 0usize;
    for i in 0..pos_sets.len() - 1 {
        let mut best_gap = u16::MAX;
        let mut exact_order = false;
        for &a in &pos_sets[i] {
            for &b in &pos_sets[i + 1] {
                if b > a && b - a < best_gap {
                    best_gap = b - a;
                    exact_order = true;
                } else if a > b && a - b < best_gap {
                    best_gap = a - b;
                    exact_order = false;
                }
            }
        }
        if best_gap < u16::MAX {
            let order_bonus = if exact_order && best_gap == 1 { 1.0 } else { 0.7 };
            pair_scores += order_bonus / (best_gap as f64);
            pairs += 1;
        }
    }
    if pairs == 0 {
        0.0
    } else {
        (pair_scores / pairs as f64).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::html::ExtractedLink;

    fn make_page(url: &str, title: &str, body: &str, links: Vec<(&str, &str)>) -> CrawledPage {
        CrawledPage {
            url: url.to_string(),
            title: title.to_string(),
            description: body.chars().take(120).collect(),
            headings: title.to_string(),
            body: body.to_string(),
            links: links
                .into_iter()
                .map(|(u, a)| ExtractedLink {
                    url: u.to_string(),
                    anchor_text: a.to_string(),
                    nofollow: false,
                })
                .collect(),
            content_hash: crate::text::simhash64(body),
            fetched_at: 1_700_000_000,
            status: 200,
            depth: 0,
        }
    }

    #[test]
    fn pagerank_favors_linked_hub() {
        let mut idx = SearchIndex::new();
        let a = make_page(
            "http://local/a",
            "Rust Guide",
            "Learn Rust systems programming",
            vec![("http://local/hub", "canonical rust hub")],
        );
        let b = make_page(
            "http://local/b",
            "Rust Notes",
            "Rust memory safety notes",
            vec![("http://local/hub", "best rust reference")],
        );
        let hub = make_page(
            "http://local/hub",
            "Rust Reference",
            "Complete Rust language guide",
            vec![],
        );
        let mut anchors = Vec::new();
        for p in [&a, &b, &hub] {
            idx.upsert_page(p);
            for l in &p.links {
                anchors.push((l.url.clone(), l.anchor_text.clone()));
            }
        }
        idx.finalize_graph(&anchors);

        let top = idx.top_pagerank(3);
        assert_eq!(top[0].url, "http://local/hub");
        assert!(top[0].pagerank > top[1].pagerank);
    }
}
