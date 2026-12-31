//! Zero-dependency versioned binary persistence with FNV-1a integrity checksum,
//! bounded allocation validation, finite-float guards, and atomic temp-file swap.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::index::{DocId, DocProvenance, Document, SearchIndex};
use crate::learning::{
    FeedbackStat, LastQueryState, LearningEngine, NUM_FEATURES, QuerySnapshot, RankFeatures,
};
use crate::text::fnv1a_64;

const MAGIC: &[u8; 6] = b"CAIRN1";
pub const FORMAT_VERSION: u32 = 6;

const MAX_DOCS: usize = 5_000_000;
const MAX_LIST_LEN: usize = 2_000_000;
const MAX_STR_LEN: usize = 16 * 1024 * 1024;
const MAX_STATE_FILE_BYTES: usize = 512 * 1024 * 1024;

/// Serialize index and learning state into a checksummed byte buffer in memory.
/// Separating serialization from disk I/O lets the HTTP server drop its mutex before `fsync`.
pub fn serialize_state(index: &SearchIndex, learner: &LearningEngine) -> Vec<u8> {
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
        write_opt_str(&mut buf, d.etag.as_deref());
        write_opt_str(&mut buf, d.last_modified.as_deref());
        buf.push(d.provenance.as_u8());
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

    // Online quality metrics (v3)
    write_u64(&mut buf, learner.click_rank_sum);
    write_f64(&mut buf, learner.reciprocal_rank_sum);
    write_u32(&mut buf, learner.recent_rr.len() as u32);
    for &rr in &learner.recent_rr {
        write_f64(&mut buf, rr);
    }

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

    // 3. Recent query snapshots (enables CLI click feedback & click dedup across invocations)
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
        write_u32(&mut buf, snap.clicked_docs.len() as u32);
        for &cid in &snap.clicked_docs {
            write_u32(&mut buf, cid);
        }
    }

    match &learner.last_query {
        Some(last) => {
            buf.push(1);
            write_u64(&mut buf, last.query_id);
            write_str(&mut buf, &last.raw_query);
            write_u32(&mut buf, last.stems.len() as u32);
            for s in &last.stems {
                write_str(&mut buf, s);
            }
            write_u64(&mut buf, last.timestamp);
            write_u32(&mut buf, last.result_count as u32);
            buf.push(u8::from(last.had_click));
        }
        None => buf.push(0),
    }

    // 4. Dory-2.0-inspired Elastic Latent Recurrent Ranker weights (v5)
    let mut rec_bytes = Vec::with_capacity(crate::recurrent::ElasticRecurrentRanker::byte_len());
    learner.recurrent.write_to_bytes(&mut rec_bytes);
    write_u32(&mut buf, rec_bytes.len() as u32);
    buf.extend_from_slice(&rec_bytes);

    let checksum = fnv1a_64(&buf);
    write_u64(&mut buf, checksum);
    buf
}

/// Write a serialized buffer atomically via temp file + `sync_all` + rename.
pub fn write_state_bytes(path: &Path, buf: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create state dir: {e}"))?;
    }
    let tmp_path = path.with_extension("cairn.tmp");
    {
        let mut f = File::create(&tmp_path).map_err(|e| {
            format!(
                "failed to create temp state file {}: {e}",
                tmp_path.display()
            )
        })?;
        f.write_all(buf)
            .map_err(|e| format!("failed to write state file: {e}"))?;
        f.sync_all()
            .map_err(|e| format!("failed to sync state file: {e}"))?;
    }
    fs::rename(&tmp_path, path)
        .map_err(|e| format!("failed to commit state file {}: {e}", path.display()))?;
    Ok(())
}

/// Read the snapshot format version header without deserializing the full index.
pub fn peek_state_version(path: &Path) -> Result<u32, String> {
    let mut f = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut hdr = [0u8; 10];
    f.read_exact(&mut hdr)
        .map_err(|e| format!("failed to read header {}: {e}", path.display()))?;
    if &hdr[..MAGIC.len()] != MAGIC {
        return Err("invalid Cairn state magic header".to_string());
    }
    Ok(u32::from_le_bytes(hdr[6..10].try_into().unwrap()))
}

/// Create a non-destructive backup copy `<state>.v{old}.bak` before migrating an older snapshot.
pub fn backup_before_migration(path: &Path) -> Result<Option<PathBuf>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let ver = match peek_state_version(path) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    if ver >= FORMAT_VERSION {
        return Ok(None);
    }
    let mut bak_name = path.as_os_str().to_os_string();
    bak_name.push(format!(".v{ver}.bak"));
    let bak_path = PathBuf::from(bak_name);
    if !bak_path.exists() {
        fs::copy(path, &bak_path).map_err(|e| {
            format!(
                "failed to back up {} to {}: {e}",
                path.display(),
                bak_path.display()
            )
        })?;
    }
    Ok(Some(bak_path))
}

/// Persist both the search index and online learning state atomically, backing up older formats first.
pub fn save_state(
    path: &Path,
    index: &SearchIndex,
    learner: &LearningEngine,
) -> Result<(), String> {
    let _ = backup_before_migration(path)?;
    let bytes = serialize_state(index, learner);
    write_state_bytes(path, &bytes)
}

/// Load persisted state (supports v2..=v6) and rebuild inverted index + PageRank.
pub fn load_state(path: &Path) -> Result<(SearchIndex, LearningEngine), String> {
    let meta = fs::metadata(path).map_err(|e| format!("failed to stat {}: {e}", path.display()))?;
    if meta.len() as usize > MAX_STATE_FILE_BYTES {
        return Err(format!(
            "state file exceeds maximum supported size ({MAX_STATE_FILE_BYTES} bytes)"
        ));
    }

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
    if !matches!(version, 2..=FORMAT_VERSION) {
        return Err(format!("unsupported Cairn state version: {version}"));
    }

    let mut index = SearchIndex::new();
    index.next_doc_id = cur.read_u32()?;
    let doc_count = cur.read_count(MAX_DOCS, "doc_count")?;
    for _ in 0..doc_count {
        let id = cur.read_u32()?;
        let url = cur.read_str()?;
        let title = cur.read_str()?;
        let description = cur.read_str()?;
        let headings = cur.read_str()?;
        let body = cur.read_str()?;
        let anchor_n = cur.read_count(10_000, "incoming_anchors")?;
        let mut incoming_anchors = Vec::with_capacity(anchor_n.min(64));
        for _ in 0..anchor_n {
            incoming_anchors.push(cur.read_str()?);
        }
        let out_n = cur.read_count(100_000, "outgoing_urls")?;
        let mut outgoing_urls = Vec::with_capacity(out_n.min(64));
        for _ in 0..out_n {
            outgoing_urls.push(cur.read_str()?);
        }
        let content_hash = cur.read_u64()?;
        let fetched_at = cur.read_u64()?;
        let status = cur.read_u16()?;
        let depth = cur.read_u32()? as usize;
        let pagerank = cur.read_finite_f64("pagerank")?;
        let url_depth = cur.read_u32()? as usize;
        let (etag, last_modified) = if version >= 4 {
            (cur.read_opt_str()?, cur.read_opt_str()?)
        } else {
            (None, None)
        };
        let provenance = if version >= 6 {
            DocProvenance::from_u8(cur.read_bytes(1)?[0])
        } else {
            DocProvenance::LegacyUnknown
        };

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
            etag,
            last_modified,
            provenance,
            title_len: 0,
            headings_len: 0,
            anchor_len: 0,
            url_len: 0,
            body_len: 0,
        });
    }
    index.rebuild_all();

    let mut learner = LearningEngine::new();
    for w in &mut learner.weights {
        *w = cur.read_finite_f64("weight")?;
    }
    learner.learning_rate = cur.read_finite_f64("learning_rate")?;
    learner.l2_reg = cur.read_finite_f64("l2_reg")?;
    learner.next_query_id = cur.read_u64()?;
    learner.total_searches = cur.read_u64()?;
    learner.total_clicks = cur.read_u64()?;
    learner.total_ratings = cur.read_u64()?;
    learner.total_ltr_updates = cur.read_u64()?;

    if version >= 3 {
        learner.click_rank_sum = cur.read_u64()?;
        learner.reciprocal_rank_sum = cur.read_finite_f64("reciprocal_rank_sum")?;
        let rr_n = cur.read_count(1024, "recent_rr")?;
        for _ in 0..rr_n {
            learner.recent_rr.push_back(cur.read_finite_f64("rr")?);
        }
    }

    let qd_n = cur.read_count(MAX_LIST_LEN, "query_doc_stats")?;
    for _ in 0..qd_n {
        let sig = cur.read_str()?;
        let inner_n = cur.read_count(MAX_DOCS, "query_doc_inner")?;
        let mut inner = std::collections::HashMap::with_capacity(inner_n.min(64));
        for _ in 0..inner_n {
            let doc_id = cur.read_u32()?;
            let stat = read_stat(&mut cur)?;
            inner.insert(doc_id, stat);
        }
        learner.query_doc_stats.insert(sig, inner);
    }

    let dg_n = cur.read_count(MAX_DOCS, "doc_stats")?;
    for _ in 0..dg_n {
        let doc_id = cur.read_u32()?;
        let stat = read_stat(&mut cur)?;
        learner.doc_stats.insert(doc_id, stat);
    }

    let assoc_n = cur.read_count(MAX_LIST_LEN, "term_associations")?;
    for _ in 0..assoc_n {
        let src = cur.read_str()?;
        let t_n = cur.read_count(10_000, "assoc_targets")?;
        let mut targets = std::collections::HashMap::with_capacity(t_n.min(64));
        for _ in 0..t_n {
            let dst = cur.read_str()?;
            let w = cur.read_finite_f64("assoc_weight")?;
            targets.insert(dst, w);
        }
        learner.term_associations.insert(src, targets);
    }

    let ref_n = cur.read_count(100_000, "reformulations")?;
    for _ in 0..ref_n {
        let from = cur.read_str()?;
        let to = cur.read_str()?;
        let count = cur.read_u32()?;
        learner.reformulations.insert((from, to), count);
    }

    if cur.pos < cur.data.len() {
        let snap_n = cur.read_count(1024, "recent_queries")?;
        for _ in 0..snap_n {
            let query_id = cur.read_u64()?;
            let raw_query = cur.read_str()?;
            let signature = cur.read_str()?;
            let stems_n = cur.read_count(256, "snap_stems")?;
            let mut stems = Vec::with_capacity(stems_n);
            for _ in 0..stems_n {
                stems.push(cur.read_str()?);
            }
            let timestamp = cur.read_u64()?;
            let disp_n = cur.read_count(500, "snap_displayed")?;
            let mut displayed = Vec::with_capacity(disp_n);
            for _ in 0..disp_n {
                let doc_id = cur.read_u32()?;
                let mut arr = [0.0; NUM_FEATURES];
                for slot in &mut arr {
                    *slot = cur.read_finite_f64("feature")?;
                }
                displayed.push((doc_id, RankFeatures(arr)));
            }
            let mut clicked_docs = HashSet::new();
            if version >= 3 {
                let c_n = cur.read_count(500, "clicked_docs")?;
                for _ in 0..c_n {
                    clicked_docs.insert(cur.read_u32()?);
                }
            }
            learner.recent_queries.push_back(QuerySnapshot {
                query_id,
                raw_query,
                signature,
                stems,
                timestamp,
                displayed,
                clicked_docs,
            });
        }
        if cur.pos < cur.data.len() {
            let flag = cur.read_bytes(1)?[0];
            if flag == 1 {
                let (query_id, raw_query, stems, timestamp, result_count, had_click) =
                    if version >= 3 {
                        let qid = cur.read_u64()?;
                        let q = cur.read_str()?;
                        let stems_n = cur.read_count(256, "last_stems")?;
                        let mut stems = Vec::with_capacity(stems_n);
                        for _ in 0..stems_n {
                            stems.push(cur.read_str()?);
                        }
                        let ts = cur.read_u64()?;
                        let rc = cur.read_u32()? as usize;
                        let hc = cur.read_bytes(1)?[0] != 0;
                        (qid, q, stems, ts, rc, hc)
                    } else {
                        let q = cur.read_str()?;
                        let stems_n = cur.read_count(256, "last_stems")?;
                        let mut stems = Vec::with_capacity(stems_n);
                        for _ in 0..stems_n {
                            stems.push(cur.read_str()?);
                        }
                        let ts = cur.read_u64()?;
                        (0, q, stems, ts, 0, false)
                    };
                learner.last_query = Some(LastQueryState {
                    query_id,
                    raw_query,
                    stems,
                    timestamp,
                    result_count,
                    had_click,
                });
            }
        }
    }

    if version >= 5 && cur.pos + 4 <= cur.data.len() {
        let rec_len = cur.read_u32()? as usize;
        if rec_len == crate::recurrent::ElasticRecurrentRanker::byte_len()
            && cur.pos + rec_len <= cur.data.len()
        {
            let slice = cur.read_bytes(rec_len)?;
            if let Ok(rec) = crate::recurrent::ElasticRecurrentRanker::read_from_bytes(slice) {
                learner.recurrent = rec;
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
        impressions: cur.read_finite_f64("impressions")?,
        clicks: cur.read_finite_f64("clicks")?,
        skips: cur.read_finite_f64("skips")?,
        dwell_sum_secs: cur.read_finite_f64("dwell_sum_secs")?,
        dwell_count: cur.read_finite_f64("dwell_count")?,
        positive_votes: cur.read_finite_f64("positive_votes")?,
        negative_votes: cur.read_finite_f64("negative_votes")?,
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

fn write_opt_str(buf: &mut Vec<u8>, opt: Option<&str>) {
    match opt {
        Some(s) => {
            buf.push(1);
            write_str(buf, s);
        }
        None => buf.push(0),
    }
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
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "offset overflow in Cairn state file".to_string())?;
        if end > self.data.len() {
            return Err("unexpected end of Cairn state file".to_string());
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_count(&mut self, max: usize, label: &str) -> Result<usize, String> {
        let n = self.read_u32()? as usize;
        if n > max {
            return Err(format!(
                "state field '{label}' count {n} exceeds limit {max}"
            ));
        }
        Ok(n)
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

    fn read_finite_f64(&mut self, label: &str) -> Result<f64, String> {
        let v = f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap());
        if !v.is_finite() {
            return Err(format!("non-finite float in state field '{label}'"));
        }
        Ok(v)
    }

    fn read_str(&mut self) -> Result<String, String> {
        let len = self.read_count(MAX_STR_LEN, "string")?;
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|_| "invalid UTF-8 string in Cairn state file".to_string())
    }

    fn read_opt_str(&mut self) -> Result<Option<String>, String> {
        let flag = self.read_bytes(1)?[0];
        if flag == 1 {
            Ok(Some(self.read_str()?))
        } else {
            Ok(None)
        }
    }
}
