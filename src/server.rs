//! Pure-Rust HTTP/1.1 JSON API server built solely on `std::net::TcpListener`.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crate::crawler::CrawlConfig;
use crate::engine::{round4, CairnEngine};
use crate::json::Json;
use crate::url::percent_decode;

const MAX_REQUEST_BYTES: usize = 512 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(10);

/// Run the HTTP/1.1 JSON API server on `addr` until `shutdown` becomes true (or forever if None).
pub fn serve(
    addr: &str,
    engine: Arc<Mutex<CairnEngine>>,
    shutdown: Option<Arc<AtomicBool>>,
) -> Result<(), String> {
    let listener =
        TcpListener::bind(addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;
    serve_on_listener(listener, engine, shutdown)
}

/// Serve on an already-bound `TcpListener` (handy for tests binding to port 0).
pub fn serve_on_listener(
    listener: TcpListener,
    engine: Arc<Mutex<CairnEngine>>,
    shutdown: Option<Arc<AtomicBool>>,
) -> Result<(), String> {
    if shutdown.is_some() {
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("failed to set nonblocking listener: {e}"))?;
    }

    loop {
        if shutdown
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            return Ok(());
        }

        match listener.accept() {
            Ok((stream, _)) => {
                let engine = Arc::clone(&engine);
                thread::spawn(move || {
                    let _ = handle_connection(stream, engine);
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(15));
            }
            Err(e) => {
                return Err(format!("accept error: {e}"));
            }
        }
    }
}

struct ParsedRequest {
    method: String,
    path: String,
    query: HashMap<String, String>,
    body: String,
}

fn handle_connection(mut stream: TcpStream, engine: Arc<Mutex<CairnEngine>>) -> Result<(), String> {
    let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(READ_TIMEOUT));

    let Some(req) = read_http_request(&mut stream)? else {
        return Ok(());
    };

    if req.method == "OPTIONS" {
        return write_response(&mut stream, 204, "No Content", "");
    }

    let (status, reason, payload) = route_request(&req, &engine);
    let body = payload.to_pretty_string();
    write_response(&mut stream, status, reason, &body)
}

fn route_request(req: &ParsedRequest, engine: &Arc<Mutex<CairnEngine>>) -> (u16, &'static str, Json) {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/api/health") => {
            let mut info = Json::object();
            info.insert("engine", Json::String("cairn-search".to_string()));
            info.insert("version", Json::String(env!("CARGO_PKG_VERSION").to_string()));
            info.insert("language", Json::String("100% safe pure Rust (std-only, zero crates)".to_string()));
            info.insert(
                "endpoints",
                Json::Array(vec![
                    Json::String("GET /api/search?q=<query>&limit=10&explain=true&adapt=true".to_string()),
                    Json::String("POST /api/feedback/click {\"query_id\":1,\"doc_id\":0,\"dwell_secs\":25}".to_string()),
                    Json::String("POST /api/feedback/rate {\"query_id\":1,\"doc_id\":0,\"rating\":1}".to_string()),
                    Json::String("POST /api/crawl {\"seeds\":[\"http://...\"],\"max_pages\":25,\"max_depth\":2}".to_string()),
                    Json::String("GET /api/stats".to_string()),
                    Json::String("GET /api/doc/<id>".to_string()),
                    Json::String("POST /api/save".to_string()),
                    Json::String("POST /api/reset-learning".to_string()),
                ]),
            );
            (200, "OK", info)
        }

        ("GET", "/api/search") => {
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
            (200, "OK", CairnEngine::search_response_json(&resp, explain))
        }

        ("POST", "/api/feedback/click") => {
            let parsed = match Json::parse(&req.body) {
                Ok(j) => j,
                Err(e) => return error_json(400, "Bad Request", &format!("invalid JSON: {e}")),
            };
            let Some(query_id) = parsed.get("query_id").and_then(Json::as_u64) else {
                return error_json(400, "Bad Request", "missing numeric 'query_id'");
            };
            let dwell_secs = parsed
                .get("dwell_secs")
                .and_then(Json::as_f64)
                .or_else(|| parsed.get("dwell_ms").and_then(Json::as_f64).map(|ms| ms / 1000.0))
                .unwrap_or(0.0);

            let mut eng = engine.lock().unwrap_or_else(|e| e.into_inner());
            let outcome = if let Some(doc_id) = parsed.get("doc_id").and_then(Json::as_u64) {
                eng.record_click(query_id, doc_id as u32, dwell_secs)
            } else if let Some(rank) = parsed.get("rank").and_then(Json::as_u64) {
                eng.record_click_by_rank(query_id, rank as usize, dwell_secs)
            } else {
                return error_json(400, "Bad Request", "provide either 'doc_id' or 1-based 'rank'");
            };

            match outcome {
                Ok(out) => {
                    let _ = eng.save();
                    let mut o = Json::object();
                    o.insert("ok", Json::Bool(true));
                    o.insert("query_id", Json::Number(out.query_id as f64));
                    o.insert("doc_id", Json::Number(out.doc_id as f64));
                    o.insert("pair_updates", Json::Number(out.pair_updates as f64));
                    o.insert("associations_updated", Json::Number(out.associations_updated as f64));
                    o.insert("new_query_doc_ctr", Json::Number(round4(out.new_query_doc_ctr)));
                    (200, "OK", o)
                }
                Err(e) => error_json(400, "Bad Request", &e),
            }
        }

        ("POST", "/api/feedback/rate") => {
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

            let mut eng = engine.lock().unwrap_or_else(|e| e.into_inner());
            match eng.record_rating(query_id, doc_id as u32, if rating >= 0 { 1 } else { -1 }) {
                Ok(out) => {
                    let _ = eng.save();
                    let mut o = Json::object();
                    o.insert("ok", Json::Bool(true));
                    o.insert("doc_id", Json::Number(out.doc_id as f64));
                    o.insert("pair_updates", Json::Number(out.pair_updates as f64));
                    o.insert("associations_updated", Json::Number(out.associations_updated as f64));
                    (200, "OK", o)
                }
                Err(e) => error_json(404, "Not Found", &e),
            }
        }

        ("POST", "/api/crawl") => {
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

            let mut cfg = CrawlConfig::default();
            if let Some(mp) = parsed.get("max_pages").and_then(Json::as_u64) {
                cfg.max_pages = (mp as usize).clamp(1, 500);
            }
            if let Some(md) = parsed.get("max_depth").and_then(Json::as_u64) {
                cfg.max_depth = (md as usize).min(8);
            }
            if let Some(th) = parsed.get("threads").and_then(Json::as_u64) {
                cfg.threads = (th as usize).clamp(1, 16);
            }
            if let Some(ms) = parsed.get("delay_ms").and_then(Json::as_u64) {
                cfg.politeness_delay = Duration::from_millis(ms.min(5000));
            }
            if let Some(sd) = parsed.get("same_domain").and_then(Json::as_bool) {
                cfg.same_domain = sd;
            }
            if let Some(rr) = parsed.get("respect_robots").and_then(Json::as_bool) {
                cfg.respect_robots = rr;
            }

            let mut eng = engine.lock().unwrap_or_else(|e| e.into_inner());
            let report = eng.crawl(&seeds, &cfg);
            let _ = eng.save();

            let mut o = Json::object();
            o.insert("pages_indexed", Json::Number(report.pages_indexed as f64));
            o.insert("pages_failed", Json::Number(report.pages_failed as f64));
            o.insert("robots_blocked", Json::Number(report.robots_blocked as f64));
            o.insert("duplicates_skipped", Json::Number(report.duplicates_skipped as f64));
            o.insert("elapsed_ms", Json::Number(report.elapsed_ms as f64));
            o.insert("total_documents", Json::Number(eng.index.doc_count() as f64));
            o.insert(
                "errors",
                Json::Array(report.errors.into_iter().map(Json::String).collect()),
            );
            (200, "OK", o)
        }

        ("GET", "/api/stats") => {
            let eng = engine.lock().unwrap_or_else(|e| e.into_inner());
            (200, "OK", eng.stats_json())
        }

        ("GET", path) if path.starts_with("/api/doc/") => {
            let raw_id = path.trim_start_matches("/api/doc/");
            let Ok(doc_id) = raw_id.parse::<u32>() else {
                return error_json(400, "Bad Request", "invalid numeric document id");
            };
            let eng = engine.lock().unwrap_or_else(|e| e.into_inner());
            match eng.document_json(doc_id) {
                Some(doc) => (200, "OK", doc),
                None => error_json(404, "Not Found", "document not found"),
            }
        }

        ("POST", "/api/save") => {
            let eng = engine.lock().unwrap_or_else(|e| e.into_inner());
            match eng.save() {
                Ok(()) => {
                    let mut o = Json::object();
                    o.insert("ok", Json::Bool(true));
                    (200, "OK", o)
                }
                Err(e) => error_json(500, "Internal Server Error", &e),
            }
        }

        ("POST", "/api/reset-learning") => {
            let mut eng = engine.lock().unwrap_or_else(|e| e.into_inner());
            eng.reset_learning();
            let _ = eng.save();
            let mut o = Json::object();
            o.insert("ok", Json::Bool(true));
            (200, "OK", o)
        }

        _ => error_json(404, "Not Found", "route not found"),
    }
}

fn error_json(status: u16, reason: &'static str, msg: &str) -> (u16, &'static str, Json) {
    let mut o = Json::object();
    o.insert("error", Json::String(msg.to_string()));
    (status, reason, o)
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

    let mut content_length = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().unwrap_or(0).min(MAX_REQUEST_BYTES);
            }
        }
    }

    let mut body_bytes = buf[header_end + sep_len..].to_vec();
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

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), parse_query_string(q)),
        None => (target.to_string(), HashMap::new()),
    };

    Ok(Some(ParsedRequest {
        method,
        path,
        query,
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

fn write_response(stream: &mut TcpStream, status: u16, reason: &str, body: &str) -> Result<(), String> {
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(resp.as_bytes())
        .map_err(|e| format!("write error: {e}"))?;
    let _ = stream.flush();
    Ok(())
}
