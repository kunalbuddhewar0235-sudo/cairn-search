//! Zero-dependency versioned binary persistence with FNV-1a integrity checksum
//! and atomic temp-file swap.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use crate::index::{DocId, Document, SearchIndex};
use crate::learning::{FeedbackStat, LearningEngine, QuerySnapshot, RankFeatures, NUM_FEATURES};
use crate::text::fnv1a_64;

const MAGIC: &[u8; 6] = b"CAIRN1";
const FORMAT_VERSION: u32 = 2;

/// Persist both the search index and online learning state atomically.
pub fn save_state(path: &Path, index: &SearchIndex, learner: &LearningEngine) -> Result<(), String> {
    let mut buf = Vec::with_capacity(64 * 1024);
    buf.extend_from_slice(MAGIC);
    write_u32(&mut buf, FORMAT_VERSION);

    // 1. Documents
    write_u32(&mut buf, index.next_doc_id);
    write_u32(&mut buf, index.docs.len() as u32);
    let mut doc_ids: Vec<DocId> = index.docs.keys().copied().collect();
    doc_ids.sort_unstable();
    for id in doc_ids {
        let d = &index.docs[&id];
        write_u32(&mut buf, d.id);
        write_str(&mut buf, &d.url);
        write_str(&mut buf, &d.title);
        write_str(&mut buf, &d.description);
        write_str(&mut buf, &d.headings);
        write_str(&mut buf, &d.body);
        write_u32(&mut buf, d.incoming_anchors.len() as u32);
        for a in &d.incoming_anchors {
            write_str(&mut buf, a);
        }
        write_u32(&mut buf, d.outgoing_urls.len() as u32);
        for u in &d.outgoing_urls {
            write_str(&mut buf, u);
        }
        write_u64(&mut buf, d.content_hash);
        write_u64(&mut buf, d.fetched_at);
        write_u16(&mut buf, d.status);
        write_u32(&mut buf, d.depth as u32);
        write_f64(&mut buf, d.pagerank);
        write_u32(&mut buf, d.url_depth as u32);
    }

    // 2. Learning state
    for &w in &learner.weights {
        write_f64(&mut buf, w);
    }
    write_f64(&mut buf, learner.learning_rate);
    write_f64(&mut buf, learner.l2_reg);
    write_u64(&mut buf, learner.next_query_id);
    write_u64(&mut buf, learner.total_searches);
    write_u64(&mut buf, learner.total_clicks);
    write_u64(&mut buf, learner.total_ratings);
    write_u64(&mut buf, learner.total_ltr_updates);

    write_u32(&mut buf, learner.query_doc_stats.len() as u32);
    for (sig, map) in &learner.query_doc_stats {
        write_str(&mut buf, sig);
        write_u32(&mut buf, map.len() as u32);
        for (&doc_id, stat) in map {
            write_u32(&mut buf, doc_id);
            write_stat(&mut buf, stat);
        }
    }

    write_u32(&mut buf, learner.doc_stats.len() as u32);
    for (&doc_id, stat) in &learner.doc_stats {
        write_u32(&mut buf, doc_id);
        write_stat(&mut buf, stat);
    }

    write_u32(&mut buf, learner.term_associations.len() as u32);
    for (src, targets) in &learner.term_associations {
        write_str(&mut buf, src);
        write_u32(&mut buf, targets.len() as u32);
        for (dst, &w) in targets {
            write_str(&mut buf, dst);
            write_f64(&mut buf, w);
        }
    }

    write_u32(&mut buf, learner.reformulations.len() as u32);
    for ((from, to), &count) in &learner.reformulations {
        write_str(&mut buf, from);
        write_str(&mut buf, to);
        write_u32(&mut buf, count);
    }

    // 3. Recent query snapshots (enables CLI click feedback across process invocations)
    let skip_n = learner.recent_queries.len().saturating_sub(64);
    let snap_count = learner.recent_queries.len() - skip_n;
    write_u32(&mut buf, snap_count as u32);
    for snap in learner.recent_queries.iter().skip(skip_n) {
        write_u64(&mut buf, snap.query_id);
        write_str(&mut buf, &snap.raw_query);
        write_str(&mut buf, &snap.signature);
        write_u32(&mut buf, snap.stems.len() as u32);
        for s in &snap.stems {
            write_str(&mut buf, s);
        }
        write_u64(&mut buf, snap.timestamp);
        write_u32(&mut buf, snap.displayed.len() as u32);
        for (doc_id, feat) in &snap.displayed {
            write_u32(&mut buf, *doc_id);
            for &x in &feat.0 {
                write_f64(&mut buf, x);
            }
        }
    }

    match &learner.last_query {
        Some((q, stems, ts)) => {
            buf.push(1);
            write_str(&mut buf, q);
            write_u32(&mut buf, stems.len() as u32);
            for s in stems {
                write_str(&mut buf, s);
            }
            write_u64(&mut buf, *ts);
        }
        None => buf.push(0),
    }

    // Integrity trailer
    let checksum = fnv1a_64(&buf);
    write_u64(&mut buf, checksum);

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create state dir: {e}"))?;
    }
    let tmp_path = path.with_extension("cairn.tmp");
    {
        let mut f = File::create(&tmp_path)
            .map_err(|e| format!("failed to create temp state file {}: {e}", tmp_path.display()))?;
        f.write_all(&buf)
            .map_err(|e| format!("failed to write state file: {e}"))?;
        f.sync_all()
            .map_err(|e| format!("failed to sync state file: {e}"))?;
    }
    fs::rename(&tmp_path, path)
        .map_err(|e| format!("failed to commit state file {}: {e}", path.display()))?;
    Ok(())
}

/// Load persisted state and rebuild inverted index + PageRank structures.
pub fn load_state(path: &Path) -> Result<(SearchIndex, LearningEngine), String> {
    let mut file =
        File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;

    if bytes.len() < MAGIC.len() + 4 + 8 {
        return Err("state file too small or corrupted".to_string());
    }
    let payload_len = bytes.len() - 8;
    let stored_sum = u64::from_le_bytes(bytes[payload_len..].try_into().unwrap());
    let actual_sum = fnv1a_64(&bytes[..payload_len]);
    if stored_sum != actual_sum {
        return Err("state file checksum mismatch".to_string());
    }

    let mut cur = Cursor::new(&bytes[..payload_len]);
    let magic = cur.read_bytes(MAGIC.len())?;
    if magic != MAGIC {
        return Err("invalid Cairn state magic header".to_string());
    }
    let version = cur.read_u32()?;
    if version != FORMAT_VERSION {
        return Err(format!("unsupported Cairn state version: {version}"));
    }

    let mut index = SearchIndex::new();
    index.next_doc_id = cur.read_u32()?;
    let doc_count = cur.read_u32()? as usize;
    for _ in 0..doc_count {
        let id = cur.read_u32()?;
        let url = cur.read_str()?;
        let title = cur.read_str()?;
        let description = cur.read_str()?;
        let headings = cur.read_str()?;
        let body = cur.read_str()?;
        let anchor_n = cur.read_u32()? as usize;
        let mut incoming_anchors = Vec::with_capacity(anchor_n);
        for _ in 0..anchor_n {
            incoming_anchors.push(cur.read_str()?);
        }
        let out_n = cur.read_u32()? as usize;
        let mut outgoing_urls = Vec::with_capacity(out_n);
        for _ in 0..out_n {
            outgoing_urls.push(cur.read_str()?);
        }
        let content_hash = cur.read_u64()?;
        let fetched_at = cur.read_u64()?;
        let status = cur.read_u16()?;
        let depth = cur.read_u32()? as usize;
        let pagerank = cur.read_f64()?;
        let url_depth = cur.read_u32()? as usize;

        index.insert_raw_document(Document {
            id,
            url,
            title,
            description,
            headings,
            body,
            incoming_anchors,
            outgoing_urls,
            content_hash,
            fetched_at,
            status,
            depth,
            pagerank,
            url_depth,
            title_len: 0,
            headings_len: 0,
            anchor_len: 0,
            url_len: 0,
            body_len: 0,
        });
    }
    index.rebuild_all();

    let mut learner = LearningEngine::new();
    for i in 0..NUM_FEATURES {
        learner.weights[i] = cur.read_f64()?;
    }
    learner.learning_rate = cur.read_f64()?;
    learner.l2_reg = cur.read_f64()?;
    learner.next_query_id = cur.read_u64()?;
    learner.total_searches = cur.read_u64()?;
    learner.total_clicks = cur.read_u64()?;
    learner.total_ratings = cur.read_u64()?;
    learner.total_ltr_updates = cur.read_u64()?;

    let qd_n = cur.read_u32()? as usize;
    for _ in 0..qd_n {
        let sig = cur.read_str()?;
        let inner_n = cur.read_u32()? as usize;
        let mut inner = std::collections::HashMap::with_capacity(inner_n);
        for _ in 0..inner_n {
            let doc_id = cur.read_u32()?;
            let stat = read_stat(&mut cur)?;
            inner.insert(doc_id, stat);
        }
        learner.query_doc_stats.insert(sig, inner);
    }

    let dg_n = cur.read_u32()? as usize;
    for _ in 0..dg_n {
        let doc_id = cur.read_u32()?;
        let stat = read_stat(&mut cur)?;
        learner.doc_stats.insert(doc_id, stat);
    }

    let assoc_n = cur.read_u32()? as usize;
    for _ in 0..assoc_n {
        let src = cur.read_str()?;
        let t_n = cur.read_u32()? as usize;
        let mut targets = std::collections::HashMap::with_capacity(t_n);
        for _ in 0..t_n {
            let dst = cur.read_str()?;
            let w = cur.read_f64()?;
            targets.insert(dst, w);
        }
        learner.term_associations.insert(src, targets);
    }

    let ref_n = cur.read_u32()? as usize;
    for _ in 0..ref_n {
        let from = cur.read_str()?;
        let to = cur.read_str()?;
        let count = cur.read_u32()?;
        learner.reformulations.insert((from, to), count);
    }

    if cur.pos < cur.data.len() {
        let snap_n = cur.read_u32()? as usize;
        for _ in 0..snap_n {
            let query_id = cur.read_u64()?;
            let raw_query = cur.read_str()?;
            let signature = cur.read_str()?;
            let stems_n = cur.read_u32()? as usize;
            let mut stems = Vec::with_capacity(stems_n);
            for _ in 0..stems_n {
                stems.push(cur.read_str()?);
            }
            let timestamp = cur.read_u64()?;
            let disp_n = cur.read_u32()? as usize;
            let mut displayed = Vec::with_capacity(disp_n);
            for _ in 0..disp_n {
                let doc_id = cur.read_u32()?;
                let mut arr = [0.0; NUM_FEATURES];
                for slot in &mut arr {
                    *slot = cur.read_f64()?;
                }
                displayed.push((doc_id, RankFeatures(arr)));
            }
            learner.recent_queries.push_back(QuerySnapshot {
                query_id,
                raw_query,
                signature,
                stems,
                timestamp,
                displayed,
            });
        }
        if cur.pos < cur.data.len() {
            let flag = cur.read_bytes(1)?[0];
            if flag == 1 {
                let q = cur.read_str()?;
                let stems_n = cur.read_u32()? as usize;
                let mut stems = Vec::with_capacity(stems_n);
                for _ in 0..stems_n {
                    stems.push(cur.read_str()?);
                }
                let ts = cur.read_u64()?;
                learner.last_query = Some((q, stems, ts));
            }
        }
    }

    Ok((index, learner))
}

fn write_stat(buf: &mut Vec<u8>, s: &FeedbackStat) {
    write_f64(buf, s.impressions);
    write_f64(buf, s.clicks);
    write_f64(buf, s.skips);
    write_f64(buf, s.dwell_sum_secs);
    write_f64(buf, s.dwell_count);
    write_f64(buf, s.positive_votes);
    write_f64(buf, s.negative_votes);
    write_u64(buf, s.last_updated);
}

fn read_stat(cur: &mut Cursor<'_>) -> Result<FeedbackStat, String> {
    Ok(FeedbackStat {
        impressions: cur.read_f64()?,
        clicks: cur.read_f64()?,
        skips: cur.read_f64()?,
        dwell_sum_secs: cur.read_f64()?,
        dwell_count: cur.read_f64()?,
        positive_votes: cur.read_f64()?,
        negative_votes: cur.read_f64()?,
        last_updated: cur.read_u64()?,
    })
}

fn write_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    write_u32(buf, s.len() as u32);
    buf.extend_from_slice(s.as_bytes());
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err("unexpected end of Cairn state file".to_string());
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_str(&mut self) -> Result<String, String> {
        let len = self.read_u32()? as usize;
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|_| "invalid UTF-8 string in Cairn state file".to_string())
    }
}
