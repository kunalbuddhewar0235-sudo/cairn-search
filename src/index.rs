//! Multi-field inverted index with BM25F scoring, rich query operators
//! (`"exact phrase"`, `-exclude`, `OR`, `site:host`, `inurl:term`, `intitle:term`,
//! `filetype:ext`, `prefix*`), incremental anchor re-indexing, BK-tree + trigram
//! spellcheck & autocomplete, PageRank, and ETag/Last-Modified tracking.

use std::collections::{HashMap, HashSet};

use crate::crawler::CrawledPage;
use crate::spell::SpellIndex;
use crate::text::{tokenize, unique_stems};
use crate::url::{ParsedUrl, url_searchable_text};

pub type DocId = u32;

const MAX_QUERY_LEN: usize = 512;
const MAX_QUERY_TERMS: usize = 24;

/// Provenance tracking separating permanent crawled documents from legacy or live results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DocProvenance {
    #[default]
    Crawled = 0,
    LegacyUnknown = 1,
    LiveSnapshot = 2,
}

impl DocProvenance {
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Crawled,
            2 => Self::LiveSnapshot,
            _ => Self::LegacyUnknown,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Crawled => "crawled",
            Self::LegacyUnknown => "legacy_unknown",
            Self::LiveSnapshot => "live_snapshot",
        }
    }
}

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
    pub etag: Option<String>,
    pub last_modified: Option<String>,
    pub provenance: DocProvenance,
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
    pub original_bm25f: f64,
    pub expansion_bm25f: f64,
    pub phrase_proximity: f64,
    pub title_coverage: f64,
    pub anchor_match: f64,
    pub pagerank_norm: f64,
    pub url_depth_score: f64,
    pub query_coverage: f64,
    pub matched_terms: usize,
    pub expanded_hits: usize,
    pub original_terms_matched: Vec<String>,
    pub expanded_terms_matched: Vec<String>,
}

/// Parsed user search query supporting `"exact phrase"`, `-exclude`, `OR`,
/// `site:host`, `inurl:term`, `intitle:term`, `filetype:ext`, and `prefix*`.
#[derive(Debug, Clone, Default)]
pub struct ParsedQuery {
    pub positive_stems: Vec<String>,
    pub prefix_terms: Vec<String>,
    pub excluded_stems: Vec<String>,
    pub phrases: Vec<Vec<String>>,
    pub site_filters: Vec<String>,
    pub inurl_filters: Vec<String>,
    pub intitle_filters: Vec<String>,
    pub filetype_filters: Vec<String>,
}

impl ParsedQuery {
    pub fn parse(raw: &str) -> Self {
        let bounded = if raw.len() > MAX_QUERY_LEN {
            let mut end = MAX_QUERY_LEN;
            while !raw.is_char_boundary(end) {
                end -= 1;
            }
            &raw[..end]
        } else {
            raw
        };

        let mut positive_raw = Vec::new();
        let mut prefix_terms = Vec::new();
        let mut excluded_stems = Vec::new();
        let mut phrases = Vec::new();
        let mut site_filters = Vec::new();
        let mut inurl_filters = Vec::new();
        let mut intitle_filters = Vec::new();
        let mut filetype_filters = Vec::new();

        let chars: Vec<char> = bounded.chars().collect();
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
                let p_stems: Vec<String> =
                    tokenize(&phrase_text).into_iter().map(|t| t.stem).collect();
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
            if token == "OR" {
                continue;
            }
            let lower = token.to_ascii_lowercase();
            if let Some(site) = lower.strip_prefix("site:") {
                let host = site.trim().trim_end_matches('/');
                if !host.is_empty() {
                    site_filters.push(host.to_string());
                }
            } else if let Some(u) = lower.strip_prefix("inurl:") {
                let clean = u.trim();
                if !clean.is_empty() {
                    inurl_filters.push(clean.to_string());
                }
            } else if let Some(t) = lower.strip_prefix("intitle:") {
                let clean = t.trim();
                if !clean.is_empty() {
                    intitle_filters.push(clean.to_string());
                }
            } else if let Some(ft) = lower.strip_prefix("filetype:") {
                let clean = ft.trim().trim_start_matches('.');
                if !clean.is_empty() {
                    filetype_filters.push(clean.to_string());
                }
            } else if let Some(neg) = token.strip_prefix('-') {
                if !neg.is_empty() {
                    for s in unique_stems(neg) {
                        if !excluded_stems.contains(&s) {
                            excluded_stems.push(s);
                        }
                    }
                }
            } else if let Some(prefix) = lower.strip_suffix('*')
                && prefix.len() >= 2
                && prefix.chars().all(char::is_alphanumeric)
            {
                prefix_terms.push(prefix.to_string());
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
                    if positive_stems.len() >= MAX_QUERY_TERMS {
                        break;
                    }
                }
            }
            if positive_stems.len() >= MAX_QUERY_TERMS {
                break;
            }
        }

        Self {
            positive_stems,
            prefix_terms,
            excluded_stems,
            phrases,
            site_filters,
            inurl_filters,
            intitle_filters,
            filetype_filters,
        }
    }

    pub fn has_filters_only(&self) -> bool {
        self.positive_stems.is_empty()
            && self.prefix_terms.is_empty()
            && (!self.site_filters.is_empty()
                || !self.inurl_filters.is_empty()
                || !self.intitle_filters.is_empty()
                || !self.filetype_filters.is_empty())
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
    pub postings: HashMap<String, HashMap<DocId, Posting>>,
    /// Raw lowercase vocab frequencies backed by a BK-tree + trigram index.
    pub vocab: HashMap<String, u32>,
    pub spell: SpellIndex,
    pub stem_surfaces: HashMap<String, HashMap<String, u32>>,
    pub doc_key_stems: HashMap<DocId, Vec<String>>,
    doc_raw_terms: HashMap<DocId, Vec<String>>,
    doc_stem_surfaces: HashMap<DocId, Vec<(String, String)>>,
    cached_max_pr: f64,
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

    /// Return cached ETag / Last-Modified validators for conditional-GET recrawling.
    pub fn url_validators(&self) -> crate::crawler::UrlValidators {
        self.docs
            .values()
            .filter(|d| d.etag.is_some() || d.last_modified.is_some())
            .map(|d| (d.url.clone(), (d.etag.clone(), d.last_modified.clone())))
            .collect()
    }

    pub fn upsert_page(&mut self, page: &CrawledPage) -> DocId {
        self.upsert_page_with_provenance(page, DocProvenance::Crawled)
    }

    pub fn upsert_page_with_provenance(
        &mut self,
        page: &CrawledPage,
        provenance: DocProvenance,
    ) -> DocId {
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
            etag: page.etag.clone(),
            last_modified: page.last_modified.clone(),
            provenance,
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

    /// Remove a document cleanly from `docs`, `url_to_id`, and all inverted-index structures.
    pub fn remove_doc(&mut self, doc_id: DocId) -> bool {
        let Some(doc) = self.docs.remove(&doc_id) else {
            return false;
        };
        if self.url_to_id.get(&doc.url).copied() == Some(doc_id) {
            self.url_to_id.remove(&doc.url);
        }
        self.remove_doc_index_entries(doc_id);
        true
    }

    pub fn insert_raw_document(&mut self, doc: Document) {
        let id = doc.id;
        if id >= self.next_doc_id {
            self.next_doc_id = id.saturating_add(1);
        }
        self.url_to_id.insert(doc.url.clone(), id);
        self.docs.insert(id, doc);
    }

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

    /// Incrementally index newly inserted/updated documents without wiping existing `incoming_anchors`.
    pub fn finalize_incremental(&mut self) {
        let dirty_ids: Vec<DocId> = self
            .docs
            .keys()
            .copied()
            .filter(|id| !self.doc_key_stems.contains_key(id))
            .collect();
        if dirty_ids.is_empty() {
            return;
        }
        for id in dirty_ids {
            self.remove_doc_index_entries(id);
            self.index_document_fields(id);
        }
        self.compute_avg_lens();
        self.compute_pagerank(12, 0.85, 1e-4);
    }

    pub fn rebuild_all(&mut self) {
        let ids: Vec<DocId> = self.docs.keys().copied().collect();
        self.postings.clear();
        self.vocab.clear();
        self.spell.clear();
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
        self.doc_key_stems.remove(&doc_id);
        if let Some(pairs) = self.doc_stem_surfaces.remove(&doc_id) {
            for (stem, raw) in pairs {
                let mut remove_stem = false;
                if let Some(map) = self.stem_surfaces.get_mut(&stem) {
                    if let Some(cnt) = map.get_mut(&raw) {
                        *cnt = cnt.saturating_sub(1);
                        if *cnt == 0 {
                            map.remove(&raw);
                        }
                    }
                    if map.is_empty() {
                        remove_stem = true;
                    }
                }
                if remove_stem {
                    self.stem_surfaces.remove(&stem);
                }
                let mut remove_posting = false;
                if let Some(map) = self.postings.get_mut(&stem) {
                    map.remove(&doc_id);
                    remove_posting = map.is_empty();
                }
                if remove_posting {
                    self.postings.remove(&stem);
                }
            }
        } else {
            self.postings.retain(|_, map| {
                map.remove(&doc_id);
                !map.is_empty()
            });
        }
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
            self.spell.insert(raw);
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

        let mut max_pr = 1.0_f64;
        for (idx, &id) in ids.iter().enumerate() {
            if let Some(doc) = self.docs.get_mut(&id) {
                doc.pagerank = rank[idx] * n as f64;
                if doc.pagerank > max_pr {
                    max_pr = doc.pagerank;
                }
            }
        }
        self.cached_max_pr = max_pr;
    }

    /// Recompute cached max PageRank after loading raw docs without re-running power iteration.
    pub fn refresh_max_pr(&mut self) {
        let mut max_pr = 1.0_f64;
        for d in self.docs.values() {
            if d.pagerank > max_pr {
                max_pr = d.pagerank;
            }
        }
        self.cached_max_pr = max_pr;
    }

    pub fn retrieve_candidates(
        &self,
        query: &str,
        expanded_stems: &[(String, f64)],
    ) -> Vec<CandidateMatch> {
        let parsed = ParsedQuery::parse(query);
        self.retrieve_candidates_parsed(&parsed, expanded_stems)
    }

    pub fn retrieve_candidates_parsed(
        &self,
        parsed: &ParsedQuery,
        expanded_stems: &[(String, f64)],
    ) -> Vec<CandidateMatch> {
        if self.docs.is_empty()
            || (parsed.positive_stems.is_empty()
                && parsed.prefix_terms.is_empty()
                && !parsed.has_filters_only())
        {
            return Vec::new();
        }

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

        let max_pr = if self.cached_max_pr >= 1.0 {
            self.cached_max_pr
        } else {
            self.docs
                .values()
                .map(|d| d.pagerank)
                .fold(1.0_f64, f64::max)
        };

        // Expand `prefix*` wildcards via the BK-tree/trigram index.
        let mut search_stems = parsed.positive_stems.clone();
        for pfx in &parsed.prefix_terms {
            for word in self.spell.autocomplete(pfx, 6) {
                for s in unique_stems(&word) {
                    if !search_stems.contains(&s) && search_stems.len() < MAX_QUERY_TERMS {
                        search_stems.push(s);
                    }
                }
            }
        }

        #[derive(Default)]
        struct Acc<'a> {
            bm25f_orig: f64,
            bm25f_exp: f64,
            title_hits: usize,
            anchor_hits: usize,
            matched_terms: usize,
            expanded_hits: usize,
            orig_terms: Vec<String>,
            exp_terms: Vec<String>,
            title_pos_sets: Vec<&'a [u16]>,
            body_pos_sets: Vec<&'a [u16]>,
        }

        let mut est_cap = 0usize;
        for stem in &search_stems {
            if let Some(m) = self.postings.get(stem) {
                est_cap = est_cap.max(m.len());
            }
        }
        let mut accs: HashMap<DocId, Acc<'_>> = HashMap::with_capacity(est_cap);

        if parsed.has_filters_only() {
            // Pure operator query (e.g., `site:docs.example` or `filetype:html`).
            for (&doc_id, doc) in &self.docs {
                if !excluded_docs.contains(&doc_id) && doc_matches_filters(doc, parsed) {
                    accs.insert(doc_id, Acc::default());
                }
            }
        } else {
            for stem in &search_stems {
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
                    if !doc_matches_filters(doc, parsed) {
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
                    acc.bm25f_orig += term_score;
                    acc.matched_terms += 1;
                    acc.orig_terms.push(stem.clone());
                    if posting.tf_title > 0 {
                        acc.title_hits += 1;
                    }
                    if posting.tf_anchor > 0 {
                        acc.anchor_hits += 1;
                    }
                    if !posting.title_positions.is_empty() {
                        acc.title_pos_sets.push(&posting.title_positions);
                    }
                    if !posting.body_positions.is_empty() {
                        acc.body_pos_sets.push(&posting.body_positions);
                    }
                }
            }
        }

        if !parsed.phrases.is_empty() {
            accs.retain(|&doc_id, _| {
                parsed
                    .phrases
                    .iter()
                    .all(|phrase| self.doc_contains_phrase(doc_id, phrase))
            });
        }

        // Strict candidate eligibility (Priority 3):
        // Learned expansion may ONLY refine scores of documents already eligible via original
        // query terms (and passing phrase/negative/filter operators). Expansion-only unrelated
        // documents are never injected into the candidate pool.
        let q_set: HashSet<&str> = search_stems.iter().map(|s| s.as_str()).collect();
        let neg_set: HashSet<&str> = parsed.excluded_stems.iter().map(|s| s.as_str()).collect();
        if !parsed.has_filters_only() {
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
                let boost = (*weight).clamp(0.0, 0.16);

                for (&doc_id, posting) in doc_map {
                    if excluded_docs.contains(&doc_id) {
                        continue;
                    }
                    // Gate strictly on existing original-term eligibility.
                    let Some(acc) = accs.get_mut(&doc_id) else {
                        continue;
                    };
                    let Some(doc) = self.docs.get(&doc_id) else {
                        continue;
                    };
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
                    acc.bm25f_exp += term_score;
                    acc.expanded_hits += 1;
                    acc.exp_terms.push(exp_stem.clone());
                }
            }
        }

        let q_len = search_stems.len().max(1) as f64;
        let mut results = Vec::with_capacity(accs.len());
        for (doc_id, acc) in accs {
            let Some(doc) = self.docs.get(&doc_id) else {
                continue;
            };
            let prox_title = proximity_score(&acc.title_pos_sets);
            let prox_body = proximity_score(&acc.body_pos_sets);
            let phrase_bonus = if !parsed.phrases.is_empty() {
                0.45
            } else {
                0.0
            };
            let phrase_proximity = (prox_title * 1.2 + prox_body * 0.7 + phrase_bonus).min(1.5);
            let title_coverage = acc.title_hits as f64 / q_len;
            let anchor_match = acc.anchor_hits as f64 / q_len;
            let pagerank_norm =
                (doc.pagerank.max(0.0).ln_1p() / max_pr.ln_1p().max(1e-6)).clamp(0.0, 1.0);
            let url_depth_score = 1.0 / (1.0 + doc.url_depth as f64 * 0.35);
            let orig_bm25f_norm = acc.bm25f_orig / (acc.bm25f_orig + 2.8);
            let exp_bm25f_norm = (acc.bm25f_exp / (acc.bm25f_exp + 2.8)).min(0.18);
            let total_bm25f = (acc.bm25f_orig + acc.bm25f_exp.min(acc.bm25f_orig * 0.25))
                / ((acc.bm25f_orig + acc.bm25f_exp.min(acc.bm25f_orig * 0.25)) + 2.8);
            let query_coverage = (acc.matched_terms as f64 / q_len).clamp(0.0, 1.0);

            results.push(CandidateMatch {
                doc_id,
                bm25f: total_bm25f,
                original_bm25f: orig_bm25f_norm,
                expansion_bm25f: exp_bm25f_norm,
                phrase_proximity,
                title_coverage,
                anchor_match,
                pagerank_norm,
                url_depth_score,
                query_coverage,
                matched_terms: acc.matched_terms,
                expanded_hits: acc.expanded_hits,
                original_terms_matched: acc.orig_terms,
                expanded_terms_matched: acc.exp_terms,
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

    /// Sub-millisecond BK-tree + trigram spelling suggestion.
    pub fn suggest_spelling(&self, raw_word: &str) -> Option<String> {
        self.spell.suggest(raw_word)
    }

    /// Fast prefix autocomplete across BK-tree vocabulary.
    pub fn autocomplete_words(&self, prefix: &str, limit: usize) -> Vec<String> {
        self.spell.autocomplete(prefix, limit)
    }

    pub fn top_pagerank(&self, limit: usize) -> Vec<&Document> {
        let mut docs: Vec<&Document> = self.docs.values().collect();
        docs.sort_by(|a, b| b.pagerank.total_cmp(&a.pagerank));
        docs.truncate(limit);
        docs
    }
}

fn doc_matches_filters(doc: &Document, parsed: &ParsedQuery) -> bool {
    if !parsed.site_filters.is_empty() && !matches_site_filters(&doc.url, &parsed.site_filters) {
        return false;
    }
    if !parsed.inurl_filters.is_empty() {
        let url_low = doc.url.to_ascii_lowercase();
        if !parsed.inurl_filters.iter().all(|f| url_low.contains(f)) {
            return false;
        }
    }
    if !parsed.intitle_filters.is_empty() {
        let title_low = doc.title.to_ascii_lowercase();
        if !parsed.intitle_filters.iter().all(|f| title_low.contains(f)) {
            return false;
        }
    }
    if !parsed.filetype_filters.is_empty() {
        let path_low = ParsedUrl::parse(&doc.url)
            .map(|u| u.path.to_ascii_lowercase())
            .unwrap_or_else(|_| doc.url.to_ascii_lowercase());
        if !parsed
            .filetype_filters
            .iter()
            .any(|ext| path_low.ends_with(&format!(".{ext}")))
        {
            return false;
        }
    }
    true
}

fn matches_site_filters(url: &str, filters: &[String]) -> bool {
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
        + w_headings
            * norm(
                p.tf_headings as f64,
                doc.headings_len as f64,
                avg.headings,
                0.55,
            )
        + w_anchor * norm(p.tf_anchor as f64, doc.anchor_len as f64, avg.anchor, 0.5)
        + w_url * norm(p.tf_url as f64, doc.url_len as f64, avg.url, 0.35)
        + w_body * norm(p.tf_body as f64, doc.body_len as f64, avg.body, 0.75)
}

fn proximity_score(pos_sets: &[&[u16]]) -> f64 {
    if pos_sets.len() < 2 {
        return 0.0;
    }
    let mut pair_scores = 0.0;
    let mut pairs = 0usize;
    for i in 0..pos_sets.len() - 1 {
        let mut best_gap = u16::MAX;
        let mut exact_order = false;
        for &a in pos_sets[i] {
            for &b in pos_sets[i + 1] {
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
            let order_bonus = if exact_order && best_gap == 1 {
                1.0
            } else {
                0.7
            };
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
            etag: Some("\"abc123\"".to_string()),
            last_modified: None,
        }
    }

    #[test]
    fn pagerank_favors_linked_hub() {
        let mut idx = SearchIndex::new();
        let a = make_page(
            "http://local/a",
            "Rust Guide",
            "Learn Rust systems",
            vec![("http://local/hub", "rust hub")],
        );
        let b = make_page(
            "http://local/b",
            "Rust Notes",
            "Rust safety notes",
            vec![("http://local/hub", "best hub")],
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
        assert_eq!(idx.top_pagerank(3)[0].url, "http://local/hub");
    }

    #[test]
    fn supports_full_query_operator_suite() {
        let mut idx = SearchIndex::new();
        idx.upsert_page(&make_page(
            "http://docs.example/guide.html",
            "Rust Web",
            "Building a safe rust crawler.",
            vec![],
        ));
        idx.upsert_page(&make_page(
            "http://blog.other/notes.md",
            "Other Guide",
            "Crawler patterns for rust systems.",
            vec![],
        ));
        idx.finalize_graph(&[]);

        assert_eq!(idx.retrieve_candidates("\"rust crawler\"", &[]).len(), 1);
        assert_eq!(idx.retrieve_candidates("rust -safe", &[]).len(), 1);
        assert_eq!(idx.retrieve_candidates("site:docs.example", &[]).len(), 1);
        assert_eq!(idx.retrieve_candidates("inurl:guide", &[]).len(), 1);
        assert_eq!(idx.retrieve_candidates("intitle:web", &[]).len(), 1);
        assert_eq!(idx.retrieve_candidates("filetype:md", &[]).len(), 1);
        assert_eq!(idx.retrieve_candidates("crawl*", &[]).len(), 2);
    }
}
