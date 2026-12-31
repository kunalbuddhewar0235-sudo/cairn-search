//! Durable append-only Write-Ahead Log (`CWAL1`) for Cairn Search.
//!
//! Appends mutations (`Click`, `Rate`, `ResetLearning`, `UpsertDoc`) in O(1) microseconds
//! instead of rewriting the full binary snapshot on every user interaction. Each record
//! carries its own FNV-1a checksum so a torn write at the tail recovers cleanly without
//! corrupting previously committed operations.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::index::DocId;
use crate::text::fnv1a_64;

const WAL_MAGIC: &[u8; 5] = b"CWAL1";
const OP_CLICK: u8 = 1;
const OP_RATE: u8 = 2;
const OP_RESET_LEARNING: u8 = 3;
const OP_UPSERT_DOC: u8 = 4;
const OP_UPSERT_DOC_V2: u8 = 5;
const MAX_WAL_RECORD_BYTES: usize = 128 * 1024;
const MAX_WAL_STRING_BYTES: usize = 64 * 1024;

/// Compact durable mutation record appended to `<state>.wal`.
#[derive(Debug, Clone, PartialEq)]
pub enum WalOp {
    Click {
        query_id: u64,
        doc_id: DocId,
        dwell_secs: f64,
    },
    Rate {
        query_id: Option<u64>,
        doc_id: DocId,
        rating: i32,
    },
    ResetLearning,
    UpsertDoc {
        url: String,
        title: String,
        description: String,
        headings: String,
        body: String,
        fetched_at: u64,
        depth: u8,
    },
    UpsertDocV2 {
        url: String,
        title: String,
        description: String,
        headings: String,
        body: String,
        fetched_at: u64,
        depth: u8,
        provenance: u8,
    },
}

/// Derive the companion WAL file path for a base state snapshot path.
pub fn wal_path_for(state_path: &Path) -> PathBuf {
    let mut name = state_path.as_os_str().to_os_string();
    name.push(".wal");
    PathBuf::from(name)
}

fn write_wal_str(out: &mut Vec<u8>, s: &str) {
    let truncated = truncate_utf8(s, MAX_WAL_STRING_BYTES);
    let bytes = truncated.as_bytes();
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn read_wal_str(payload: &[u8], pos: &mut usize) -> Option<String> {
    if *pos + 4 > payload.len() {
        return None;
    }
    let len = u32::from_le_bytes(payload[*pos..*pos + 4].try_into().ok()?) as usize;
    *pos += 4;
    if len > MAX_WAL_STRING_BYTES || *pos + len > payload.len() {
        return None;
    }
    let s = std::str::from_utf8(&payload[*pos..*pos + len])
        .ok()?
        .to_string();
    *pos += len;
    Some(s)
}

/// Append a single checksummed record to the WAL file.
pub fn append_wal(state_path: &Path, op: &WalOp) -> Result<(), String> {
    let path = wal_path_for(state_path);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create WAL dir: {e}"))?;
    }
    let mut payload = Vec::with_capacity(64);
    match op {
        WalOp::Click {
            query_id,
            doc_id,
            dwell_secs,
        } => {
            payload.push(OP_CLICK);
            payload.extend_from_slice(&query_id.to_le_bytes());
            payload.extend_from_slice(&doc_id.to_le_bytes());
            payload.extend_from_slice(&dwell_secs.to_le_bytes());
        }
        WalOp::Rate {
            query_id,
            doc_id,
            rating,
        } => {
            payload.push(OP_RATE);
            match query_id {
                Some(q) => {
                    payload.push(1);
                    payload.extend_from_slice(&q.to_le_bytes());
                }
                None => payload.push(0),
            }
            payload.extend_from_slice(&doc_id.to_le_bytes());
            payload.extend_from_slice(&rating.to_le_bytes());
        }
        WalOp::ResetLearning => {
            payload.push(OP_RESET_LEARNING);
        }
        WalOp::UpsertDoc {
            url,
            title,
            description,
            headings,
            body,
            fetched_at,
            depth,
        } => {
            payload.push(OP_UPSERT_DOC);
            write_wal_str(&mut payload, url);
            write_wal_str(&mut payload, title);
            write_wal_str(&mut payload, description);
            write_wal_str(&mut payload, headings);
            write_wal_str(&mut payload, body);
            payload.extend_from_slice(&fetched_at.to_le_bytes());
            payload.push(*depth);
            if payload.len() > MAX_WAL_RECORD_BYTES {
                return Err("WAL UpsertDoc record exceeds 128 KB limit".to_string());
            }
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
            payload.push(OP_UPSERT_DOC_V2);
            write_wal_str(&mut payload, url);
            write_wal_str(&mut payload, title);
            write_wal_str(&mut payload, description);
            write_wal_str(&mut payload, headings);
            write_wal_str(&mut payload, body);
            payload.extend_from_slice(&fetched_at.to_le_bytes());
            payload.push(*depth);
            payload.push(*provenance);
            if payload.len() > MAX_WAL_RECORD_BYTES {
                return Err("WAL UpsertDocV2 record exceeds 128 KB limit".to_string());
            }
        }
    }
    let checksum = fnv1a_64(&payload);

    let exists_nonempty = fs::metadata(&path).is_ok_and(|m| m.len() >= WAL_MAGIC.len() as u64);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("failed to open WAL {}: {e}", path.display()))?;
    if !exists_nonempty {
        file.write_all(WAL_MAGIC)
            .map_err(|e| format!("failed to write WAL header: {e}"))?;
    }
    file.write_all(&(payload.len() as u32).to_le_bytes())
        .map_err(|e| format!("failed to write WAL len: {e}"))?;
    file.write_all(&payload)
        .map_err(|e| format!("failed to write WAL payload: {e}"))?;
    file.write_all(&checksum.to_le_bytes())
        .map_err(|e| format!("failed to write WAL checksum: {e}"))?;
    file.flush()
        .map_err(|e| format!("failed to flush WAL: {e}"))?;
    Ok(())
}

/// Replay all valid committed records from the WAL, stopping cleanly at any truncated/corrupt tail.
pub fn read_wal(state_path: &Path) -> Vec<WalOp> {
    let path = wal_path_for(state_path);
    let Ok(mut file) = File::open(&path) else {
        return Vec::new();
    };
    let mut bytes = Vec::new();
    if file.read_to_end(&mut bytes).is_err() || bytes.len() < WAL_MAGIC.len() {
        return Vec::new();
    }
    if &bytes[..WAL_MAGIC.len()] != WAL_MAGIC {
        return Vec::new();
    }

    let mut ops = Vec::new();
    let mut pos = WAL_MAGIC.len();
    while pos + 4 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if len == 0 || len > MAX_WAL_RECORD_BYTES || pos + len + 8 > bytes.len() {
            break;
        }
        let payload = &bytes[pos..pos + len];
        let stored_sum = u64::from_le_bytes(bytes[pos + len..pos + len + 8].try_into().unwrap());
        pos += len + 8;
        if fnv1a_64(payload) != stored_sum {
            break;
        }
        if let Some(op) = decode_op(payload) {
            ops.push(op);
        }
    }
    ops
}

/// Current WAL byte length on disk (used to trigger automatic compaction).
pub fn wal_size_bytes(state_path: &Path) -> u64 {
    fs::metadata(wal_path_for(state_path))
        .map(|m| m.len())
        .unwrap_or(0)
}

/// Remove the WAL file after compacting state into the base binary snapshot.
pub fn clear_wal(state_path: &Path) -> Result<(), String> {
    let path = wal_path_for(state_path);
    if path.exists() {
        fs::remove_file(&path)
            .map_err(|e| format!("failed to clear WAL {}: {e}", path.display()))?;
    }
    Ok(())
}

/// Inspect WAL consistency: returns `(valid_records, byte_len, has_corrupt_or_torn_tail)`.
pub fn inspect_wal(state_path: &Path) -> (usize, u64, bool) {
    let path = wal_path_for(state_path);
    let Ok(mut file) = File::open(&path) else {
        return (0, 0, false);
    };
    let mut bytes = Vec::new();
    if file.read_to_end(&mut bytes).is_err() {
        return (0, 0, true);
    }
    let byte_len = bytes.len() as u64;
    if byte_len == 0 {
        return (0, 0, false);
    }
    if bytes.len() < WAL_MAGIC.len() || &bytes[..WAL_MAGIC.len()] != WAL_MAGIC {
        return (0, byte_len, true);
    }
    let mut count = 0usize;
    let mut pos = WAL_MAGIC.len();
    let mut corrupt = false;
    while pos < bytes.len() {
        if pos + 4 > bytes.len() {
            corrupt = true;
            break;
        }
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if len == 0 || len > MAX_WAL_RECORD_BYTES || pos + len + 8 > bytes.len() {
            corrupt = true;
            break;
        }
        let payload = &bytes[pos..pos + len];
        let stored_sum = u64::from_le_bytes(bytes[pos + len..pos + len + 8].try_into().unwrap());
        pos += len + 8;
        if fnv1a_64(payload) != stored_sum {
            corrupt = true;
            break;
        }
        if decode_op(payload).is_some() {
            count += 1;
        } else {
            corrupt = true;
            break;
        }
    }
    (count, byte_len, corrupt)
}

fn decode_op(payload: &[u8]) -> Option<WalOp> {
    let tag = *payload.first()?;
    match tag {
        OP_CLICK if payload.len() == 1 + 8 + 4 + 8 => {
            let query_id = u64::from_le_bytes(payload[1..9].try_into().ok()?);
            let doc_id = u32::from_le_bytes(payload[9..13].try_into().ok()?);
            let dwell_secs = f64::from_le_bytes(payload[13..21].try_into().ok()?);
            if !dwell_secs.is_finite() || dwell_secs < 0.0 {
                return None;
            }
            Some(WalOp::Click {
                query_id,
                doc_id,
                dwell_secs,
            })
        }
        OP_RATE => {
            let has_q = *payload.get(1)?;
            let (query_id, off) = if has_q == 1 {
                if payload.len() != 1 + 1 + 8 + 4 + 4 {
                    return None;
                }
                (
                    Some(u64::from_le_bytes(payload[2..10].try_into().ok()?)),
                    10,
                )
            } else {
                if payload.len() != 1 + 1 + 4 + 4 {
                    return None;
                }
                (None, 2)
            };
            let doc_id = u32::from_le_bytes(payload[off..off + 4].try_into().ok()?);
            let rating = i32::from_le_bytes(payload[off + 4..off + 8].try_into().ok()?);
            Some(WalOp::Rate {
                query_id,
                doc_id,
                rating,
            })
        }
        OP_RESET_LEARNING if payload.len() == 1 => Some(WalOp::ResetLearning),
        OP_UPSERT_DOC => {
            let mut pos = 1;
            let url = read_wal_str(payload, &mut pos)?;
            let title = read_wal_str(payload, &mut pos)?;
            let description = read_wal_str(payload, &mut pos)?;
            let headings = read_wal_str(payload, &mut pos)?;
            let body = read_wal_str(payload, &mut pos)?;
            if pos + 9 != payload.len() {
                return None;
            }
            let fetched_at = u64::from_le_bytes(payload[pos..pos + 8].try_into().ok()?);
            let depth = payload[pos + 8];
            Some(WalOp::UpsertDoc {
                url,
                title,
                description,
                headings,
                body,
                fetched_at,
                depth,
            })
        }
        OP_UPSERT_DOC_V2 => {
            let mut pos = 1;
            let url = read_wal_str(payload, &mut pos)?;
            let title = read_wal_str(payload, &mut pos)?;
            let description = read_wal_str(payload, &mut pos)?;
            let headings = read_wal_str(payload, &mut pos)?;
            let body = read_wal_str(payload, &mut pos)?;
            if pos + 10 != payload.len() {
                return None;
            }
            let fetched_at = u64::from_le_bytes(payload[pos..pos + 8].try_into().ok()?);
            let depth = payload[pos + 8];
            let provenance = payload[pos + 9];
            Some(WalOp::UpsertDocV2 {
                url,
                title,
                description,
                headings,
                body,
                fetched_at,
                depth,
                provenance,
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wal_appends_replays_and_tolerates_torn_tail() {
        let base =
            std::env::temp_dir().join(format!("cairn_wal_test_{}.state", std::process::id()));
        let _ = clear_wal(&base);

        append_wal(
            &base,
            &WalOp::Click {
                query_id: 7,
                doc_id: 3,
                dwell_secs: 24.5,
            },
        )
        .unwrap();
        append_wal(
            &base,
            &WalOp::Rate {
                query_id: Some(7),
                doc_id: 3,
                rating: 1,
            },
        )
        .unwrap();
        append_wal(
            &base,
            &WalOp::UpsertDoc {
                url: "https://example.org/rust-wal".to_string(),
                title: "Rust WAL".to_string(),
                description: "Append-only log".to_string(),
                headings: "Rust WAL".to_string(),
                body: "Rust WAL handles durable incremental upserts.".to_string(),
                fetched_at: 1_700_000_000,
                depth: 1,
            },
        )
        .unwrap();

        // Simulate torn write at tail
        let mut f = OpenOptions::new()
            .append(true)
            .open(wal_path_for(&base))
            .unwrap();
        f.write_all(&[99, 0, 0, 0, 1, 2, 3]).unwrap();

        let replayed = read_wal(&base);
        assert_eq!(replayed.len(), 3);
        assert_eq!(
            replayed[0],
            WalOp::Click {
                query_id: 7,
                doc_id: 3,
                dwell_secs: 24.5
            }
        );
        assert_eq!(
            replayed[2],
            WalOp::UpsertDoc {
                url: "https://example.org/rust-wal".to_string(),
                title: "Rust WAL".to_string(),
                description: "Append-only log".to_string(),
                headings: "Rust WAL".to_string(),
                body: "Rust WAL handles durable incremental upserts.".to_string(),
                fetched_at: 1_700_000_000,
                depth: 1,
            }
        );
        let _ = clear_wal(&base);
    }
}
