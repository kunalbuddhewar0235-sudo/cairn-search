//! Pure-Rust HTTP/1.1 JSON API server built solely on `std::net`.
//!
//! Includes a bounded worker pool, proper `405 Method Not Allowed` responses,
//! chunked request body decoding, SSRF protection for non-loopback bindings,
//! optional `CAIRN_API_TOKEN` bearer authentication, and lock-free atomic disk flushes.

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

use crate::crawler::CrawlConfig;
use crate::engine::{CairnEngine, round4};
use crate::http_client::decode_chunked;
use crate::json::Json;
use crate::safety::RateLimiter;
use crate::storage::write_state_bytes;
use crate::url::percent_decode;

const MAX_REQUEST_BYTES: usize = 512 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(10);
const WORKER_THREADS: usize = 16;
const MAX_QUEUED_CONNS: usize = 128;

/// Server hardening and runtime configuration.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub block_private_ips: bool,
    pub cors_origin: String,
    pub api_token: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            block_private_ips: false,
            cors_origin: "http://127.0.0.1".to_string(),
            api_token: std::env::var("CAIRN_API_TOKEN")
                .ok()
                .filter(|s| !s.is_empty()),
        }
    }
}

/// Run the HTTP/1.1 JSON API server on `addr` until `shutdown` becomes true (or forever if None).
pub fn serve(
    addr: &str,
    engine: Arc<Mutex<CairnEngine>>,
    shutdown: Option<Arc<AtomicBool>>,
) -> Result<(), String> {
    let listener = TcpListener::bind(addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;
    let is_loopback = listener.local_addr().is_ok_and(|a| a.ip().is_loopback());
    let cfg = ServerConfig {
        block_private_ips: !is_loopback,
        cors_origin: if is_loopback {
            "*".to_string()
        } else {
            String::new()
        },
        api_token: std::env::var("CAIRN_API_TOKEN")
            .ok()
            .filter(|s| !s.is_empty()),
    };
    serve_with_config(listener, engine, shutdown, cfg)
}

/// Serve on an already-bound `TcpListener` with default loopback-friendly config.
pub fn serve_on_listener(
    listener: TcpListener,
    engine: Arc<Mutex<CairnEngine>>,
    shutdown: Option<Arc<AtomicBool>>,
) -> Result<(), String> {
    let cfg = ServerConfig {
        block_private_ips: false,
        cors_origin: "*".to_string(),
        api_token: None,
    };
    serve_with_config(listener, engine, shutdown, cfg)
}

/// Serve with an explicit `ServerConfig`, bounded worker pool, and per-IP rate limiter.
pub fn serve_with_config(
    listener: TcpListener,
    engine: Arc<Mutex<CairnEngine>>,
    shutdown: Option<Arc<AtomicBool>>,
    config: ServerConfig,
) -> Result<(), String> {
    if shutdown.is_some() {
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("failed to set nonblocking listener: {e}"))?;
    }

    let queue: Arc<(Mutex<VecDeque<TcpStream>>, Condvar)> =
        Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
    let stop_flag = shutdown.unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let cfg = Arc::new(config);
    let save_lock: Arc<Mutex<()>> = Arc::new(Mutex::new(()));
    let rate_limiter = Arc::new(Mutex::new(RateLimiter::new(120.0, 40.0)));

    let mut workers = Vec::with_capacity(WORKER_THREADS);
    for _ in 0..WORKER_THREADS {
        let queue = Arc::clone(&queue);
        let engine = Arc::clone(&engine);
        let stop = Arc::clone(&stop_flag);
        let cfg = Arc::clone(&cfg);
        let save_lock = Arc::clone(&save_lock);

        workers.push(thread::spawn(move || {
            loop {
                let stream = {
                    let (lock, cvar) = &*queue;
                    let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if let Some(conn) = q.pop_front() {
                            break conn;
                        }
                        if stop.load(Ordering::Relaxed) {
                            return;
                        }
                        let res = cvar.wait_timeout(q, Duration::from_millis(50));
                        q = res.unwrap_or_else(|e| e.into_inner()).0;
                    }
                };
                let _ = handle_connection(stream, &engine, &cfg, &save_lock);
            }
        }));
    }

    let result = loop {
        if stop_flag.load(Ordering::Relaxed) {
            break Ok(());
        }
        match listener.accept() {
            Ok((mut stream, peer)) => {
                let allowed = rate_limiter
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .allow(peer.ip());
                if !allowed {
                    let body = r#"{"error":"rate limit exceeded"}"#;
                    let _ = write_response(
                        &mut stream,
                        429,
                        "Too Many Requests",
                        body,
                        None,
                        &cfg.cors_origin,
                    );
                    continue;
                }
                let (lock, cvar) = &*queue;
                let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                if q.len() >= MAX_QUEUED_CONNS {
                    drop(q);
                    let body = r#"{"error":"server busy"}"#;
                    let _ = write_response(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        body,
                        None,
                        &cfg.cors_origin,
                    );
                } else {
                    q.push_back(stream);
                    cvar.notify_one();
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                stop_flag.store(true, Ordering::Relaxed);
                break Err(format!("accept error: {e}"));
            }
        }
    };

    let (_, cvar) = &*queue;
    cvar.notify_all();
    for w in workers {
        let _ = w.join();
    }
    result
}

struct ParsedRequest {
    method: String,
    path: String,
    query: HashMap<String, String>,
    headers: HashMap<String, String>,
    body: String,
}

fn handle_connection(
    mut stream: TcpStream,
    engine: &Arc<Mutex<CairnEngine>>,
    cfg: &ServerConfig,
    save_lock: &Arc<Mutex<()>>,
) -> Result<(), String> {
    let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(READ_TIMEOUT));

    let req = match read_http_request(&mut stream) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(msg) => {
            let body = json_error_body(&msg);
            return write_response(
                &mut stream,
                400,
                "Bad Request",
                &body,
                None,
                &cfg.cors_origin,
            );
        }
    };

    if req.method == "OPTIONS" {
        return write_response(&mut stream, 204, "No Content", "", None, &cfg.cors_origin);
    }

    let (status, reason, allow, payload) = route_request(&req, engine, cfg, save_lock);
    let body = payload.to_pretty_string();
    write_response(&mut stream, status, reason, &body, allow, &cfg.cors_origin)
}

fn require_auth(req: &ParsedRequest, cfg: &ServerConfig) -> bool {
    let Some(expected) = &cfg.api_token else {
        return true;
    };
    let provided = req.headers.get("authorization").and_then(|v| {
        v.strip_prefix("Bearer ")
            .or_else(|| v.strip_prefix("bearer "))
    });
    provided == Some(expected.as_str())
}

fn flush_snapshot(
    snap: Option<(std::path::PathBuf, Vec<u8>)>,
    save_lock: &Arc<Mutex<()>>,
) -> Result<(), String> {
    if let Some((path, bytes)) = snap {
        let _guard = save_lock.lock().unwrap_or_else(|e| e.into_inner());
        write_state_bytes(&path, &bytes)?;
        let _ = crate::wal::clear_wal(&path);
    }
    Ok(())
}

type RouteResult = (u16, &'static str, Option<&'static str>, Json);

fn route_request(
    req: &ParsedRequest,
    engine: &Arc<Mutex<CairnEngine>>,
    cfg: &ServerConfig,
    save_lock: &Arc<Mutex<()>>,
) -> RouteResult {
    let method = req.method.as_str();
    match req.path.as_str() {
        "/" | "/api/health" => {
            if method != "GET" {
                return method_not_allowed("GET, OPTIONS");
            }
            let mut info = Json::object();
            info.insert("engine", Json::String("cairn-search".to_string()));
            info.insert(
                "version",
                Json::String(env!("CARGO_PKG_VERSION").to_string()),
            );
            info.insert(
                "tls_backend",
                Json::String(crate::engine::tls_backend_name().to_string()),
            );
            info.insert(
                "endpoints",
                Json::Array(vec![
                    Json::String("GET /api/search?q=<query>&limit=10&explain=true&adapt=true".to_string()),
                    Json::String("GET /api/suggest?q=<prefix>&limit=6".to_string()),
                    Json::String("POST /api/feedback/click {\"query_id\":1,\"doc_id\":0,\"dwell_secs\":25}".to_string()),
                    Json::String("POST /api/feedback/rate {\"query_id\":1,\"doc_id\":0,\"rating\":1}".to_string()),
                    Json::String("POST /api/crawl {\"seeds\":[\"https://...\"],\"max_pages\":25,\"max_depth\":2}".to_string()),
                    Json::String("GET /api/stats".to_string()),
                    Json::String("GET /api/doc/<id>".to_string()),
                    Json::String("POST /api/compact".to_string()),
                    Json::String("POST /api/save".to_string()),
                    Json::String("POST /api/reset-learning".to_string()),
                ]),
            );
            (200, "OK", None, info)
        }

        "/api/suggest" => {
            if method != "GET" {
                return method_not_allowed("GET, OPTIONS");
            }
            let q = req.query.get("q").map(|s| s.as_str()).unwrap_or("");
            let limit = req
                .query
                .get("limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(6)
                .clamp(1, 20);
            let eng = engine.lock().unwrap_or_else(|e| e.into_inner());
            let resp = eng.autocomplete(q, limit);
            let mut o = Json::object();
            if let Some(ans) = resp.instant_answer {
                let mut ao = Json::object();
                ao.insert("kind", Json::String(ans.kind.to_string()));
                ao.insert("expression", Json::String(ans.expression));
                ao.insert("result", Json::String(ans.result));
                o.insert("instant_answer", ao);
            }
            o.insert(
                "suggestions",
                Json::Array(resp.suggestions.into_iter().map(Json::String).collect()),
            );
            (200, "OK", None, o)
        }

        "/api/search" => {
            if method != "GET" {
                return method_not_allowed("GET, OPTIONS");
            }
            let q = req.query.get("q").map(|s| s.as_str()).unwrap_or("");
            if q.trim().is_empty() {
                return error_json(400, "Bad Request", "missing required query parameter 'q'");
            }
            let limit = req
                .query
                .get("limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10)
                .clamp(1, 50);
            let explain = req
                .query
                .get("explain")
                .is_some_and(|s| s == "true" || s == "1");
            let adapt = req
                .query
                .get("adapt")
                .map(|s| s != "false" && s != "0")
                .unwrap_or(true);

            let mut eng = engine.lock().unwrap_or_else(|e| e.into_inner());
            let resp = eng.search(q, limit, adapt);
            (
                200,
                "OK",
                None,
                CairnEngine::search_response_json(&resp, explain),
            )
        }

        "/api/feedback/click" => {
            if method != "POST" {
                return method_not_allowed("POST, OPTIONS");
            }
            if !require_auth(req, cfg) {
                return error_json(401, "Unauthorized", "missing or invalid Bearer token");
            }
            let parsed = match Json::parse(&req.body) {
                Ok(j) => j,
                Err(e) => return error_json(400, "Bad Request", &format!("invalid JSON: {e}")),
            };
            let Some(query_id) = parsed.get("query_id").and_then(Json::as_u64) else {
                return error_json(
                    400,
                    "Bad Request",
                    "missing non-negative integer 'query_id'",
                );
            };
            let dwell_secs = if let Some(val) = parsed.get("dwell_secs") {
                let Some(d) = val.as_f64() else {
                    return error_json(400, "Bad Request", "'dwell_secs' must be a number");
                };
                if !d.is_finite() || d < 0.0 {
                    return error_json(400, "Bad Request", "'dwell_secs' must be finite and >= 0");
                }
                d
            } else if let Some(val) = parsed.get("dwell_ms") {
                let Some(ms) = val.as_f64() else {
                    return error_json(400, "Bad Request", "'dwell_ms' must be a number");
                };
                if !ms.is_finite() || ms < 0.0 {
                    return error_json(400, "Bad Request", "'dwell_ms' must be finite and >= 0");
                }
                ms / 1000.0
            } else {
                0.0
            };

            let outcome = {
                let mut eng = engine.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(doc_id) = parsed.get("doc_id").and_then(Json::as_u64) {
                    eng.record_click(query_id, doc_id as u32, dwell_secs)
                } else if let Some(rank) = parsed.get("rank").and_then(Json::as_u64) {
                    eng.record_click_by_rank(query_id, rank as usize, dwell_secs)
                } else {
                    return error_json(
                        400,
                        "Bad Request",
                        "provide either 'doc_id' or 1-based 'rank'",
                    );
                }
            };

            match outcome {
                Ok(out) => {
                    let mut o = Json::object();
                    o.insert("ok", Json::Bool(true));
                    o.insert("query_id", Json::Number(out.query_id as f64));
                    o.insert("doc_id", Json::Number(out.doc_id as f64));
                    o.insert("pair_updates", Json::Number(out.pair_updates as f64));
                    o.insert(
                        "associations_updated",
                        Json::Number(out.associations_updated as f64),
                    );
                    o.insert(
                        "new_query_doc_ctr",
                        Json::Number(round4(out.new_query_doc_ctr)),
                    );
                    o.insert("deduplicated", Json::Bool(out.deduplicated));
                    (200, "OK", None, o)
                }
                Err(e) => error_json(400, "Bad Request", &e),
            }
        }

        "/api/feedback/rate" => {
            if method != "POST" {
                return method_not_allowed("POST, OPTIONS");
            }
            if !require_auth(req, cfg) {
                return error_json(401, "Unauthorized", "missing or invalid Bearer token");
            }
            let parsed = match Json::parse(&req.body) {
                Ok(j) => j,
                Err(e) => return error_json(400, "Bad Request", &format!("invalid JSON: {e}")),
            };
            let Some(doc_id) = parsed.get("doc_id").and_then(Json::as_u64) else {
                return error_json(400, "Bad Request", "missing numeric 'doc_id'");
            };
            let Some(rating) = parsed.get("rating").and_then(Json::as_i64) else {
                return error_json(400, "Bad Request", "missing integer 'rating' (1 or -1)");
            };
            let query_id = parsed.get("query_id").and_then(Json::as_u64);

            let outcome = {
                let mut eng = engine.lock().unwrap_or_else(|e| e.into_inner());
                eng.record_rating(query_id, doc_id as u32, if rating >= 0 { 1 } else { -1 })
            };

            match outcome {
                Ok(out) => {
                    let mut o = Json::object();
                    o.insert("ok", Json::Bool(true));
                    o.insert("doc_id", Json::Number(out.doc_id as f64));
                    o.insert("pair_updates", Json::Number(out.pair_updates as f64));
                    o.insert(
                        "associations_updated",
                        Json::Number(out.associations_updated as f64),
                    );
                    (200, "OK", None, o)
                }
                Err(e) => error_json(404, "Not Found", &e),
            }
        }

        "/api/crawl" => {
            if method != "POST" {
                return method_not_allowed("POST, OPTIONS");
            }
            if !require_auth(req, cfg) {
                return error_json(401, "Unauthorized", "missing or invalid Bearer token");
            }
            let parsed = match Json::parse(&req.body) {
                Ok(j) => j,
                Err(e) => return error_json(400, "Bad Request", &format!("invalid JSON: {e}")),
            };
            let Some(seeds_json) = parsed.get("seeds").and_then(Json::as_array) else {
                return error_json(400, "Bad Request", "missing 'seeds' string array");
            };
            let seeds: Vec<String> = seeds_json
                .iter()
                .filter_map(Json::as_str)
                .map(|s| s.to_string())
                .collect();
            if seeds.is_empty() {
                return error_json(400, "Bad Request", "'seeds' array must not be empty");
            }

            let mut crawl_cfg = CrawlConfig::default();
            crawl_cfg.http.block_private_ips = cfg.block_private_ips;

            if let Some(mp_val) = parsed.get("max_pages") {
                let Some(mp) = mp_val.as_u64() else {
                    return error_json(
                        400,
                        "Bad Request",
                        "'max_pages' must be a positive integer",
                    );
                };
                if mp == 0 || mp > 500 {
                    return error_json(400, "Bad Request", "'max_pages' must be between 1 and 500");
                }
                crawl_cfg.max_pages = mp as usize;
            }
            if let Some(md) = parsed.get("max_depth").and_then(Json::as_u64) {
                if md > 8 {
                    return error_json(400, "Bad Request", "'max_depth' must be between 0 and 8");
                }
                crawl_cfg.max_depth = md as usize;
            }
            if let Some(th) = parsed.get("threads").and_then(Json::as_u64) {
                if th == 0 || th > 16 {
                    return error_json(400, "Bad Request", "'threads' must be between 1 and 16");
                }
                crawl_cfg.threads = th as usize;
            }
            if let Some(ms) = parsed.get("delay_ms").and_then(Json::as_u64) {
                crawl_cfg.politeness_delay = Duration::from_millis(ms.min(5000));
            }
            if let Some(sd) = parsed.get("same_domain").and_then(Json::as_bool) {
                crawl_cfg.same_domain = sd;
            }
            if let Some(rr) = parsed.get("respect_robots").and_then(Json::as_bool) {
                crawl_cfg.respect_robots = rr;
            }

            let (report, total_docs, snap) = {
                let mut eng = engine.lock().unwrap_or_else(|e| e.into_inner());
                let rep = eng.crawl(&seeds, &crawl_cfg);
                let total = eng.index.doc_count();
                let snap = eng.serialize_snapshot();
                (rep, total, snap)
            };
            let _ = flush_snapshot(snap, save_lock);

            let mut o = Json::object();
            o.insert("pages_indexed", Json::Number(report.pages_indexed as f64));
            o.insert("pages_failed", Json::Number(report.pages_failed as f64));
            o.insert("robots_blocked", Json::Number(report.robots_blocked as f64));
            o.insert(
                "duplicates_skipped",
                Json::Number(report.duplicates_skipped as f64),
            );
            o.insert(
                "not_modified_skipped",
                Json::Number(report.not_modified_skipped as f64),
            );
            o.insert(
                "sitemap_urls_found",
                Json::Number(report.sitemap_urls_found as f64),
            );
            o.insert("elapsed_ms", Json::Number(report.elapsed_ms as f64));
            o.insert("total_documents", Json::Number(total_docs as f64));
            o.insert(
                "errors",
                Json::Array(report.errors.into_iter().map(Json::String).collect()),
            );
            (200, "OK", None, o)
        }

        "/api/compact" => {
            if method != "POST" {
                return method_not_allowed("POST, OPTIONS");
            }
            if !require_auth(req, cfg) {
                return error_json(401, "Unauthorized", "missing or invalid Bearer token");
            }
            let eng = engine.lock().unwrap_or_else(|e| e.into_inner());
            match eng.compact() {
                Ok(reclaimed) => {
                    let mut o = Json::object();
                    o.insert("ok", Json::Bool(true));
                    o.insert("wal_bytes_compacted", Json::Number(reclaimed as f64));
                    (200, "OK", None, o)
                }
                Err(e) => error_json(500, "Internal Server Error", &e),
            }
        }

        "/api/stats" => {
            if method != "GET" {
                return method_not_allowed("GET, OPTIONS");
            }
            let eng = engine.lock().unwrap_or_else(|e| e.into_inner());
            (200, "OK", None, eng.stats_json())
        }

        "/api/save" => {
            if method != "POST" {
                return method_not_allowed("POST, OPTIONS");
            }
            if !require_auth(req, cfg) {
                return error_json(401, "Unauthorized", "missing or invalid Bearer token");
            }
            let snap = {
                let eng = engine.lock().unwrap_or_else(|e| e.into_inner());
                eng.serialize_snapshot()
            };
            match flush_snapshot(snap, save_lock) {
                Ok(()) => {
                    let mut o = Json::object();
                    o.insert("ok", Json::Bool(true));
                    (200, "OK", None, o)
                }
                Err(e) => error_json(500, "Internal Server Error", &e),
            }
        }

        "/api/reset-learning" => {
            if method != "POST" {
                return method_not_allowed("POST, OPTIONS");
            }
            if !require_auth(req, cfg) {
                return error_json(401, "Unauthorized", "missing or invalid Bearer token");
            }
            let snap = {
                let mut eng = engine.lock().unwrap_or_else(|e| e.into_inner());
                eng.reset_learning();
                eng.serialize_snapshot()
            };
            let _ = flush_snapshot(snap, save_lock);
            let mut o = Json::object();
            o.insert("ok", Json::Bool(true));
            (200, "OK", None, o)
        }

        path if path.starts_with("/api/doc/") => {
            if method != "GET" {
                return method_not_allowed("GET, OPTIONS");
            }
            let raw_id = path.trim_start_matches("/api/doc/");
            let Ok(doc_id) = raw_id.parse::<u32>() else {
                return error_json(400, "Bad Request", "invalid numeric document id");
            };
            let eng = engine.lock().unwrap_or_else(|e| e.into_inner());
            match eng.document_json(doc_id) {
                Some(doc) => (200, "OK", None, doc),
                None => error_json(404, "Not Found", "document not found"),
            }
        }

        _ => error_json(404, "Not Found", "route not found"),
    }
}

fn error_json(status: u16, reason: &'static str, msg: &str) -> RouteResult {
    let mut o = Json::object();
    o.insert("error", Json::String(msg.to_string()));
    (status, reason, None, o)
}

fn method_not_allowed(allow: &'static str) -> RouteResult {
    let mut o = Json::object();
    o.insert("error", Json::String("method not allowed".to_string()));
    (405, "Method Not Allowed", Some(allow), o)
}

fn json_error_body(msg: &str) -> String {
    let mut o = Json::object();
    o.insert("error", Json::String(msg.to_string()));
    o.to_pretty_string()
}

fn read_http_request(stream: &mut TcpStream) -> Result<Option<ParsedRequest>, String> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end;
    let sep_len;

    loop {
        let n = match stream.read(&mut chunk) {
            Ok(0) => return Ok(None),
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                return Ok(None);
            }
            Err(e) => return Err(format!("read error: {e}")),
        };
        buf.extend_from_slice(&chunk[..n]);
        if buf.len() > MAX_REQUEST_BYTES {
            return Err("request exceeded maximum allowed size".to_string());
        }
        if let Some((idx, s_len)) = find_header_end(&buf) {
            header_end = idx;
            sep_len = s_len;
            break;
        }
    }

    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.lines();
    let Some(req_line) = lines.next() else {
        return Ok(None);
    };
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_ascii_uppercase();
    let target = parts.next().unwrap_or("/");

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));

    let mut body_bytes = buf[header_end + sep_len..].to_vec();
    if is_chunked {
        while !body_bytes.windows(5).any(|w| w == b"0\r\n\r\n") {
            let n = match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            };
            body_bytes.extend_from_slice(&chunk[..n]);
            if body_bytes.len() > MAX_REQUEST_BYTES {
                return Err("chunked request body exceeded maximum allowed size".to_string());
            }
        }
        body_bytes = decode_chunked(&body_bytes, MAX_REQUEST_BYTES)?;
    } else if let Some(cl_raw) = headers.get("content-length") {
        let content_length = cl_raw
            .parse::<usize>()
            .map_err(|_| "invalid Content-Length header".to_string())?;
        if content_length > MAX_REQUEST_BYTES {
            return Err("request body exceeded maximum allowed size".to_string());
        }
        while body_bytes.len() < content_length {
            let n = match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            };
            body_bytes.extend_from_slice(&chunk[..n]);
            if body_bytes.len() > MAX_REQUEST_BYTES {
                return Err("request body exceeded maximum allowed size".to_string());
            }
        }
        body_bytes.truncate(content_length);
    }

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), parse_query_string(q)),
        None => (target.to_string(), HashMap::new()),
    };

    Ok(Some(ParsedRequest {
        method,
        path,
        query,
        headers,
        body: String::from_utf8_lossy(&body_bytes).into_owned(),
    }))
}

fn find_header_end(buf: &[u8]) -> Option<(usize, usize)> {
    for i in 0..buf.len() {
        if buf[i..].starts_with(b"\r\n\r\n") {
            return Some((i, 4));
        }
        if buf[i..].starts_with(b"\n\n") {
            return Some((i, 2));
        }
    }
    None
}

fn parse_query_string(raw: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in raw.split('&') {
        if pair.is_empty() {
            continue;
        }
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(percent_decode(k), percent_decode(v));
        } else {
            map.insert(percent_decode(pair), String::new());
        }
    }
    map
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &str,
    allow: Option<&str>,
    cors_origin: &str,
) -> Result<(), String> {
    let mut extra = String::new();
    if let Some(a) = allow {
        extra.push_str(&format!("Allow: {a}\r\n"));
    }
    if !cors_origin.is_empty() {
        extra.push_str(&format!(
            "Access-Control-Allow-Origin: {cors_origin}\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n"
        ));
    }
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nReferrer-Policy: no-referrer\r\nContent-Security-Policy: default-src 'none'\r\n{extra}Connection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(resp.as_bytes())
        .map_err(|e| format!("write error: {e}"))?;
    let _ = stream.flush();
    Ok(())
}
