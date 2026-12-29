//! Multi-field inverted index with BM25F scoring, query operators
//! (`"exact phrase"`, `-exclude`, `site:host`), incremental anchor re-indexing,
//! positional phrase/proximity boosting, PageRank link authority, surface-word
//! display mapping, and spell correction.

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

/// Parsed user search query supporting `"exact phrase"`, `-exclude`, and `site:host`.
#[derive(Debug, Clone, Default)]
pub struct ParsedQuery {
    pub positive_stems: Vec<String>,
    pub excluded_stems: Vec<String>,
    pub phrases: Vec<Vec<String>>,
    pub site_filters: Vec<String>,
}

impl ParsedQuery {
    pub fn parse(raw: &str) -> Self {
        let mut positive_raw = Vec::new();
        let mut excluded_stems = Vec::new();
        let mut phrases = Vec::new();
        let mut site_filters = Vec::new();

        let chars: Vec<char> = raw.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
            if i >= chars.len() {
                break;
            }
            if chars[i] == '"' {
                i += 1;
                let start = i;
                while i < chars.len() && chars[i] != '"' {
                    i += 1;
                }
                let phrase_text: String = chars[start..i].iter().collect();
                if i < chars.len() {
                    i += 1;
                }
                let p_stems: Vec<String> = tokenize(&phrase_text)
                    .into_iter()
                    .map(|t| t.stem)
                    .collect();
                if !p_stems.is_empty() {
                    for s in &p_stems {
                        positive_raw.push(s.clone());
                    }
                    phrases.push(p_stems);
                }
                continue;
            }

            let start = i;
            while i < chars.len() && !chars[i].is_whitespace() {
                i += 1;
            }
            let token: String = chars[start..i].iter().collect();
            if let Some(site) = token
                .strip_prefix("site:")
                .or_else(|| token.strip_prefix("SITE:"))
            {
                let host = site.trim().trim_end_matches('/').to_ascii_lowercase();
                if !host.is_empty() {
                    site_filters.push(host);
                }
            } else if let Some(neg) = token.strip_prefix('-') {
                if !neg.is_empty() {
                    for s in unique_stems(neg) {
                        if !excluded_stems.contains(&s) {
                            excluded_stems.push(s);
                        }
                    }
                }
            } else {
                positive_raw.push(token);
            }
        }

        let mut seen = HashSet::new();
        let mut positive_stems = Vec::new();
        for piece in positive_raw {
            for s in unique_stems(&piece) {
                if seen.insert(s.clone()) && !excluded_stems.contains(&s) {
                    positive_stems.push(s);
                }
            }
        }

        Self {
            positive_stems,
            excluded_stems,
            phrases,
            site_filters,
        }
    }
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
    /// stem -> (doc_id -> Posting)
    pub postings: HashMap<String, HashMap<DocId, Posting>>,
    /// raw lowercase token -> corpus document frequency (for spelling suggestions)
    pub vocab: HashMap<String, u32>,
    /// stem -> (raw token -> count) for human-friendly display of expanded terms
    pub stem_surfaces: HashMap<String, HashMap<String, u32>>,
    /// doc_id -> list of stems from title & headings (used by query-expansion learning)
    pub doc_key_stems: HashMap<DocId, Vec<String>>,
    /// doc_id -> set of raw lowercase vocab words indexed from this doc (for incremental removal)
    doc_raw_terms: HashMap<DocId, Vec<String>>,
    /// doc_id -> map of (stem -> raw) contributed for display counts
    doc_stem_surfaces: HashMap<DocId, Vec<(String, String)>>,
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

    /// Return the most common original surface form for a normalized stem.
    pub fn display_word(&self, stem: &str) -> String {
        self.stem_surfaces
            .get(stem)
            .and_then(|counts| {
                counts
                    .iter()
                    .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.len().cmp(&a.0.len())))
                    .map(|(w, _)| w.clone())
            })
            .unwrap_or_else(|| stem.to_string())
    }

    /// Insert or update a crawled page in the index incrementally.
    pub fn upsert_page(&mut self, page: &CrawledPage) -> DocId {
        let doc_id = if let Some(&existing) = self.url_to_id.get(&page.url) {
            self.remove_doc_index_entries(existing);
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
    }

    /// Incrementally attach anchor texts (re-indexing only documents whose anchors changed)
    /// and recompute average field lengths + PageRank.
    pub fn finalize_graph(&mut self, extra_anchors: &[(String, String)]) {
        let mut grouped: HashMap<DocId, Vec<String>> = HashMap::new();
        for (target_url, anchor_text) in extra_anchors {
            if anchor_text.trim().is_empty() {
                continue;
            }
            if let Some(&target_id) = self.url_to_id.get(target_url) {
                let list = grouped.entry(target_id).or_default();
                if list.len() < 64 && !list.iter().any(|a| a == anchor_text) {
                    list.push(anchor_text.clone());
                }
            }
        }

        let mut dirty_ids = Vec::new();
        let all_ids: Vec<DocId> = self.docs.keys().copied().collect();
        for id in all_ids {
            let new_anchors = grouped.remove(&id).unwrap_or_default();
            if let Some(doc) = self.docs.get_mut(&id) {
                if doc.incoming_anchors != new_anchors {
                    doc.incoming_anchors = new_anchors;
                    dirty_ids.push(id);
                } else if !self.doc_key_stems.contains_key(&id) {
                    dirty_ids.push(id);
                }
            }
        }

        for id in dirty_ids {
            self.remove_doc_index_entries(id);
            self.index_document_fields(id);
        }

        self.compute_avg_lens();
        self.compute_pagerank(40, 0.85, 1e-6);
    }

    /// Recompute postings and stats cleanly after loading raw documents from disk.
    pub fn rebuild_all(&mut self) {
        let ids: Vec<DocId> = self.docs.keys().copied().collect();
        self.postings.clear();
        self.vocab.clear();
        self.stem_surfaces.clear();
        self.doc_key_stems.clear();
        self.doc_raw_terms.clear();
        self.doc_stem_surfaces.clear();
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

    fn remove_doc_index_entries(&mut self, doc_id: DocId) {
        if let Some(raw_terms) = self.doc_raw_terms.remove(&doc_id) {
            for raw in raw_terms {
                if let Some(cnt) = self.vocab.get_mut(&raw) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        self.vocab.remove(&raw);
                    }
                }
            }
        }
        if let Some(pairs) = self.doc_stem_surfaces.remove(&doc_id) {
            for (stem, raw) in pairs {
                if let Some(map) = self.stem_surfaces.get_mut(&stem) {
                    if let Some(cnt) = map.get_mut(&raw) {
                        *cnt = cnt.saturating_sub(1);
                        if *cnt == 0 {
                            map.remove(&raw);
                        }
                    }
                    if map.is_empty() {
                        self.stem_surfaces.remove(&stem);
                    }
                }
            }
        }
        if let Some(stems) = self.doc_key_stems.remove(&doc_id) {
            // Also clean postings across any stem referencing this doc_id.
            let _ = stems;
        }
        self.postings.retain(|_, map| {
            map.remove(&doc_id);
            !map.is_empty()
        });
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
        let mut seen_surface: Vec<(String, String)> = Vec::new();
        let mut key_stems_seen = HashSet::new();
        let mut key_stems = Vec::new();

        let mut record_surface = |stem: &str, raw: &str| {
            if seen_raw.insert(raw.to_string()) {
                seen_surface.push((stem.to_string(), raw.to_string()));
            }
        };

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
            record_surface(&tok.stem, &tok.raw);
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
            record_surface(&tok.stem, &tok.raw);
            if key_stems_seen.insert(tok.stem.clone()) {
                key_stems.push(tok.stem.clone());
            }
            add_posting(&tok.stem, doc_id, &|p| {
                p.tf_headings = p.tf_headings.saturating_add(1);
            });
        }
        for tok in &anchor_toks {
            record_surface(&tok.stem, &tok.raw);
            add_posting(&tok.stem, doc_id, &|p| {
                p.tf_anchor = p.tf_anchor.saturating_add(1);
            });
        }
        for tok in &url_toks {
            record_surface(&tok.stem, &tok.raw);
            add_posting(&tok.stem, doc_id, &|p| {
                p.tf_url = p.tf_url.saturating_add(1);
            });
        }
        for tok in &body_toks {
            record_surface(&tok.stem, &tok.raw);
            let pos = tok.position.min(u16::MAX as usize) as u16;
            add_posting(&tok.stem, doc_id, &|p| {
                p.tf_body = p.tf_body.saturating_add(1);
                if p.body_positions.len() < 64 {
                    p.body_positions.push(pos);
                }
            });
        }

        let raw_list: Vec<String> = seen_raw.into_iter().collect();
        for raw in &raw_list {
            *self.vocab.entry(raw.clone()).or_insert(0) += 1;
        }
        for (stem, raw) in &seen_surface {
            *self
                .stem_surfaces
                .entry(stem.clone())
                .or_default()
                .entry(raw.clone())
                .or_insert(0) += 1;
        }
        self.doc_raw_terms.insert(doc_id, raw_list);
        self.doc_stem_surfaces.insert(doc_id, seen_surface);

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
                    if let Some(&target_id) = self.url_to_id.get(target_url)
                        && target_id != id
                        && let Some(&t_idx) = id_to_idx.get(&target_id)
                        && seen_targets.insert(t_idx)
                    {
                        outgoing[idx].push(t_idx);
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

        for (idx, &id) in ids.iter().enumerate() {
            if let Some(doc) = self.docs.get_mut(&id) {
                doc.pagerank = rank[idx] * n as f64;
            }
        }
    }

    /// Retrieve candidate documents matching query terms, honoring `"phrases"`,
    /// `-exclusions`, `site:` filters, and learned expansion terms.
    pub fn retrieve_candidates(
        &self,
        query: &str,
        expanded_stems: &[(String, f64)],
    ) -> Vec<CandidateMatch> {
        let parsed = ParsedQuery::parse(query);
        if parsed.positive_stems.is_empty() || self.docs.is_empty() {
            return Vec::new();
        }

        // Precompute excluded document IDs.
        let mut excluded_docs = HashSet::new();
        for neg in &parsed.excluded_stems {
            if let Some(doc_map) = self.postings.get(neg) {
                for &doc_id in doc_map.keys() {
                    excluded_docs.insert(doc_id);
                }
            }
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

        for stem in &parsed.positive_stems {
            let Some(doc_map) = self.postings.get(stem) else {
                continue;
            };
            let df = doc_map.len() as f64;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.05);

            for (&doc_id, posting) in doc_map {
                if excluded_docs.contains(&doc_id) {
                    continue;
                }
                let Some(doc) = self.docs.get(&doc_id) else {
                    continue;
                };
                if !matches_site_filters(&doc.url, &parsed.site_filters) {
                    continue;
                }
                let pseudo_tf = bm25f_pseudo_tf(
                    posting,
                    doc,
                    &self.avg_lens,
                    w_title,
                    w_headings,
                    w_anchor,
                    w_url,
                    w_body,
                );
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

        // Enforce exact phrase constraints if user used quotes.
        if !parsed.phrases.is_empty() {
            accs.retain(|&doc_id, _| {
                parsed
                    .phrases
                    .iter()
                    .all(|phrase| self.doc_contains_phrase(doc_id, phrase))
            });
        }

        // Soft learned query-expansion terms (only boost eligible candidates).
        let q_set: HashSet<&str> = parsed.positive_stems.iter().map(|s| s.as_str()).collect();
        let neg_set: HashSet<&str> = parsed.excluded_stems.iter().map(|s| s.as_str()).collect();
        for (exp_stem, weight) in expanded_stems {
            if q_set.contains(exp_stem.as_str())
                || neg_set.contains(exp_stem.as_str())
                || *weight <= 0.01
            {
                continue;
            }
            let Some(doc_map) = self.postings.get(exp_stem) else {
                continue;
            };
            let df = doc_map.len() as f64;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.05);
            let boost = (*weight).clamp(0.0, 0.25);

            for (&doc_id, posting) in doc_map {
                if excluded_docs.contains(&doc_id) {
                    continue;
                }
                if !parsed.phrases.is_empty() && !accs.contains_key(&doc_id) {
                    continue;
                }
                let Some(doc) = self.docs.get(&doc_id) else {
                    continue;
                };
                if !matches_site_filters(&doc.url, &parsed.site_filters) {
                    continue;
                }
                let pseudo_tf = bm25f_pseudo_tf(
                    posting,
                    doc,
                    &self.avg_lens,
                    w_title,
                    w_headings,
                    w_anchor,
                    w_url,
                    w_body,
                );
                let term_score = boost * idf * ((pseudo_tf * (k1 + 1.0)) / (pseudo_tf + k1));
                let acc = accs.entry(doc_id).or_default();
                acc.bm25f += term_score;
                acc.expanded_hits += 1;
            }
        }

        let q_len = parsed.positive_stems.len() as f64;
        let mut results = Vec::with_capacity(accs.len());
        for (doc_id, acc) in accs {
            let Some(doc) = self.docs.get(&doc_id) else {
                continue;
            };
            let prox_title = proximity_score(&acc.title_pos_sets);
            let prox_body = proximity_score(&acc.body_pos_sets);
            let phrase_bonus = if !parsed.phrases.is_empty() { 0.45 } else { 0.0 };
            let phrase_proximity = (prox_title * 1.2 + prox_body * 0.7 + phrase_bonus).min(1.5);
            let title_coverage = acc.title_hits as f64 / q_len;
            let anchor_match = acc.anchor_hits as f64 / q_len;
            let pagerank_norm =
                (doc.pagerank.max(0.0).ln_1p() / max_pr.ln_1p().max(1e-6)).clamp(0.0, 1.0);
            let url_depth_score = 1.0 / (1.0 + doc.url_depth as f64 * 0.35);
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

    fn doc_contains_phrase(&self, doc_id: DocId, phrase: &[String]) -> bool {
        if phrase.is_empty() {
            return true;
        }
        if phrase.len() == 1 {
            return self
                .postings
                .get(&phrase[0])
                .is_some_and(|m| m.contains_key(&doc_id));
        }
        let check_field = |in_title: bool| -> bool {
            let Some(first_map) = self.postings.get(&phrase[0]) else {
                return false;
            };
            let Some(first_post) = first_map.get(&doc_id) else {
                return false;
            };
            let starts = if in_title {
                &first_post.title_positions
            } else {
                &first_post.body_positions
            };
            for &start_pos in starts {
                let mut ok = true;
                for (offset, stem) in phrase.iter().enumerate().skip(1) {
                    let expected = start_pos.saturating_add(offset as u16);
                    let found = self
                        .postings
                        .get(stem)
                        .and_then(|m| m.get(&doc_id))
                        .is_some_and(|p| {
                            if in_title {
                                p.title_positions.contains(&expected)
                            } else {
                                p.body_positions.contains(&expected)
                            }
                        });
                    if !found {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return true;
                }
            }
            false
        };
        check_field(true) || check_field(false)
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

fn matches_site_filters(url: &str, filters: &[String]) -> bool {
    if filters.is_empty() {
        return true;
    }
    let Ok(parsed) = ParsedUrl::parse(url) else {
        return false;
    };
    let host = parsed.host.trim_end_matches('.');
    filters
        .iter()
        .any(|f| host == f || host.ends_with(&format!(".{f}")))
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

    #[test]
    fn supports_phrase_exclude_and_site_operators() {
        let mut idx = SearchIndex::new();
        idx.upsert_page(&make_page(
            "http://docs.example/a",
            "Rust Web",
            "Building a safe rust crawler in pure standard library.",
            vec![],
        ));
        idx.upsert_page(&make_page(
            "http://blog.other/b",
            "Rust Guide",
            "Crawler patterns for rust systems.",
            vec![],
        ));
        idx.finalize_graph(&[]);

        let phrase = idx.retrieve_candidates("\"rust crawler\"", &[]);
        assert_eq!(phrase.len(), 1);
        assert_eq!(idx.docs[&phrase[0].doc_id].url, "http://docs.example/a");

        let excluded = idx.retrieve_candidates("rust -safe", &[]);
        assert_eq!(excluded.len(), 1);
        assert_eq!(idx.docs[&excluded[0].doc_id].url, "http://blog.other/b");

        let site = idx.retrieve_candidates("rust site:docs.example", &[]);
        assert_eq!(site.len(), 1);
        assert_eq!(idx.docs[&site[0].doc_id].url, "http://docs.example/a");
    }
}
