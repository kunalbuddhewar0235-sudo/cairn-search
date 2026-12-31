use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use cairn_search::crawler::CrawlConfig;
use cairn_search::demo::start_demo_site;
use cairn_search::engine::CairnEngine;
use cairn_search::json::Json;
use cairn_search::server;

fn crawl_demo_engine() -> CairnEngine {
    let site = start_demo_site().expect("demo site should start");
    let mut engine = CairnEngine::new(None);
    let cfg = CrawlConfig {
        max_pages: 40,
        max_depth: 3,
        threads: 4,
        politeness_delay: Duration::from_millis(2),
        same_domain: true,
        respect_robots: true,
        ..CrawlConfig::default()
    };
    let report = engine.crawl(std::slice::from_ref(&site.base_url), &cfg);
    assert!(
        report.pages_indexed >= 8,
        "expected >= 8 pages indexed, got {}",
        report.pages_indexed
    );
    assert!(
        report.robots_blocked >= 1,
        "expected /private/secret.html to be blocked by robots.txt"
    );
    assert!(
        !engine
            .index
            .docs
            .values()
            .any(|d| d.url.contains("/private/")),
        "disallowed robots.txt path must never enter index"
    );
    assert!(
        report.duplicates_skipped >= 1,
        "expected SimHash mirror copy to be skipped"
    );
    assert!(
        engine
            .index
            .docs
            .values()
            .any(|d| d.url.contains("/ranking/bm25f.html")),
        "301 redirect target /ranking/bm25f.html should be indexed"
    );
    engine
}

#[test]
fn crawler_respects_robots_redirects_and_simhash_dedup() {
    let engine = crawl_demo_engine();
    let top_pr = engine.index.top_pagerank(3);
    assert!(!top_pr.is_empty());
    assert!(top_pr[0].pagerank >= top_pr[top_pr.len() - 1].pagerank);
}

#[test]
fn search_genuinely_improves_with_user_clicks_and_dwell() {
    let mut engine = crawl_demo_engine();
    let initial = engine.search("rust search", 8, true);
    assert!(initial.hits.len() >= 3);

    // Pick a result initially ranked below #1 and repeatedly click it with long dwell.
    let target = initial
        .hits
        .iter()
        .find(|h| h.rank >= 3)
        .expect("expected a result ranked 3rd or lower")
        .clone();
    let initial_rank = target.rank;
    let initial_score = target.score;

    for _ in 0..6 {
        let q = engine.search("rust search", 8, true);
        engine
            .record_click(q.query_id, target.doc_id, 45.0)
            .expect("click feedback should succeed");
    }

    let after = engine.search("rust search", 8, true);
    let updated = after
        .hits
        .iter()
        .find(|h| h.doc_id == target.doc_id)
        .expect("target doc should still appear");

    assert!(
        updated.rank < initial_rank,
        "expected doc #{} to climb from rank {initial_rank}, got {}",
        target.doc_id,
        updated.rank
    );
    assert!(
        updated.score > initial_score,
        "expected score to rise from {initial_score} to {}",
        updated.score
    );
    assert!(engine.learner.total_ltr_updates > 0);
    assert!(!engine.learner.expanded_terms("rust search", 5).is_empty());

    // Learning on "rust ranking" must NOT cause Online Learning to hijack "rust crawler".
    for _ in 0..5 {
        let q = engine.search("rust ranking", 5, true);
        if let Some(ltr_doc) = q.hits.iter().find(|h| h.url.contains("online-ltr")) {
            engine
                .record_click(q.query_id, ltr_doc.doc_id, 40.0)
                .unwrap();
        }
    }
    let crawler_resp = engine.search("rust crawler", 5, true);
    assert!(
        crawler_resp.hits[0].url.contains("polite-crawling"),
        "expected Polite Concurrent Rust Web Crawler to remain #1 for 'rust crawler', got '{}'",
        crawler_resp.hits[0].url
    );
}

#[test]
fn persistence_round_trip_preserves_index_and_learned_state() {
    let mut engine = crawl_demo_engine();
    let resp = engine.search("online learning", 5, true);
    assert!(!resp.hits.is_empty());
    let first_id = resp.hits[0].doc_id;
    engine.record_click(resp.query_id, first_id, 30.0).unwrap();

    let state_path =
        std::env::temp_dir().join(format!("cairn_roundtrip_{}.state", std::process::id()));
    engine.state_path = Some(state_path.clone());
    engine.save().expect("save should succeed");

    let reloaded = CairnEngine::open(&state_path).expect("reload should succeed");
    assert_eq!(reloaded.index.doc_count(), engine.index.doc_count());
    assert_eq!(reloaded.learner.total_clicks, 1);
    assert_eq!(
        reloaded.learner.total_ltr_updates,
        engine.learner.total_ltr_updates
    );
    assert!(!reloaded.learner.recent_queries.is_empty());

    let _ = std::fs::remove_file(&state_path);
}

#[test]
fn spelling_correction_and_reformulation_learning_work() {
    let mut engine = crawl_demo_engine();
    let typo = engine.search("cralwer", 5, true);
    assert!(
        typo.spell_suggestions
            .iter()
            .any(|(_, sugg)| sugg.contains("crawl")),
        "expected spelling suggestion for 'cralwer', got {:?}",
        typo.spell_suggestions
    );

    let _ = engine.search("rust bm25f ranking", 5, true);
    let _ = engine.search("rust bm25f pagerank", 5, true);
    let related = engine.learner.related_queries("rust bm25f ranking", 3);
    assert!(
        related.iter().any(|q| q == "rust bm25f pagerank"),
        "expected learned reformulation suggestion, got {related:?}"
    );
}

#[test]
fn http_json_api_search_click_and_stats_roundtrip() {
    let engine = Arc::new(Mutex::new(crawl_demo_engine()));
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind api listener");
    let port = listener.local_addr().unwrap().port();
    let shutdown = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&shutdown);
    let srv_engine = Arc::clone(&engine);

    let handle = thread::spawn(move || {
        let _ = server::serve_on_listener(listener, srv_engine, Some(flag));
    });

    // GET /api/search
    let search_body = send_raw_http(
        port,
        "GET /api/search?q=ranking&explain=true&limit=5 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    );
    let search_json = Json::parse(&search_body).expect("valid search JSON");
    let query_id = search_json.get("query_id").unwrap().as_u64().unwrap();
    let hits = search_json.get("hits").unwrap().as_array().unwrap();
    assert!(!hits.is_empty());
    let doc_id = hits[0].get("doc_id").unwrap().as_u64().unwrap();

    // POST /api/feedback/click
    let click_payload = format!(r#"{{"query_id":{query_id},"doc_id":{doc_id},"dwell_secs":28.5}}"#);
    let click_req = format!(
        "POST /api/feedback/click HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{click_payload}",
        click_payload.len()
    );
    let click_body = send_raw_http(port, &click_req);
    let click_json = Json::parse(&click_body).expect("valid click JSON");
    assert_eq!(click_json.get("ok").unwrap().as_bool(), Some(true));

    // GET /api/stats
    let stats_body = send_raw_http(
        port,
        "GET /api/stats HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    );
    let stats_json = Json::parse(&stats_body).expect("valid stats JSON");
    assert_eq!(stats_json.get("total_clicks").unwrap().as_u64(), Some(1));
    assert!(
        stats_json
            .get("mean_reciprocal_rank")
            .unwrap()
            .as_f64()
            .unwrap()
            > 0.0
    );

    // Duplicate click on same (query_id, doc_id) is deduplicated.
    let dup_body = send_raw_http(port, &click_req);
    let dup_json = Json::parse(&dup_body).expect("valid dup click JSON");
    assert_eq!(dup_json.get("deduplicated").unwrap().as_bool(), Some(true));

    shutdown.store(true, Ordering::Relaxed);
    let _ = handle.join();
}

#[test]
fn api_rejects_invalid_dwell_max_pages_wrong_methods_and_decodes_chunked_post() {
    let engine = Arc::new(Mutex::new(crawl_demo_engine()));
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind api listener");
    let port = listener.local_addr().unwrap().port();
    let shutdown = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&shutdown);
    let srv_engine = Arc::clone(&engine);

    let handle = thread::spawn(move || {
        let _ = server::serve_on_listener(listener, srv_engine, Some(flag));
    });

    let (status_405, hdr_405, _) = send_raw_http_full(
        port,
        "POST /api/stats HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(status_405, 405);
    assert!(hdr_405.contains("Allow: GET, OPTIONS"));

    let search_body = send_raw_http(
        port,
        "GET /api/search?q=rust+ranking&limit=5 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    );
    let qid = Json::parse(&search_body)
        .unwrap()
        .get("query_id")
        .unwrap()
        .as_u64()
        .unwrap();

    // Reject 1e999 overflow and negative dwell_secs.
    for payload in [
        format!(r#"{{"query_id":{qid},"rank":1,"dwell_secs":1e999}}"#),
        format!(r#"{{"query_id":{qid},"rank":1,"dwell_secs":-10}}"#),
    ] {
        let req = format!(
            "POST /api/feedback/click HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        let (code, _, _) = send_raw_http_full(port, &req);
        assert_eq!(code, 400, "expected 400 for payload {payload}");
    }

    // Reject max_pages: 0.
    let mp0 = r#"{"seeds":["http://127.0.0.1:1"],"max_pages":0}"#;
    let mp_req = format!(
        "POST /api/crawl HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{mp0}",
        mp0.len()
    );
    let (mp_code, _, _) = send_raw_http_full(port, &mp_req);
    assert_eq!(mp_code, 400);

    // Chunked POST body decodes properly.
    let json_payload = format!(r#"{{"query_id":{qid},"rank":1,"dwell_secs":12}}"#);
    let chunked_req = format!(
        "POST /api/feedback/click HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{json_payload}\r\n0\r\n\r\n",
        json_payload.len()
    );
    let (chunk_code, _, chunk_body) = send_raw_http_full(port, &chunked_req);
    assert_eq!(chunk_code, 200);
    assert_eq!(
        Json::parse(&chunk_body)
            .unwrap()
            .get("ok")
            .unwrap()
            .as_bool(),
        Some(true)
    );

    shutdown.store(true, Ordering::Relaxed);
    let _ = handle.join();
}

#[test]
fn api_enforces_bearer_token_and_ssrf_guard() {
    let engine = Arc::new(Mutex::new(CairnEngine::new(None)));
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind listener");
    let port = listener.local_addr().unwrap().port();
    let shutdown = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&shutdown);
    let srv_engine = Arc::clone(&engine);
    let cfg = server::ServerConfig {
        block_private_ips: true,
        cors_origin: String::new(),
        api_token: Some("secret-token".to_string()),
    };

    let handle = thread::spawn(move || {
        let _ = server::serve_with_config(listener, srv_engine, Some(flag), cfg);
    });

    let body = r#"{"seeds":["http://127.0.0.1:80"],"max_pages":2}"#;
    let unauth_req = format!(
        "POST /api/crawl HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let (code_401, _, _) = send_raw_http_full(port, &unauth_req);
    assert_eq!(code_401, 401);

    let auth_req = format!(
        "POST /api/crawl HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-token\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let (code_200, _, resp_body) = send_raw_http_full(port, &auth_req);
    assert_eq!(code_200, 200);
    let parsed = Json::parse(&resp_body).unwrap();
    assert_eq!(parsed.get("pages_indexed").unwrap().as_u64(), Some(0));
    let errs = parsed.get("errors").unwrap().as_array().unwrap();
    assert!(
        errs.iter()
            .any(|e| e.as_str().is_some_and(|s| s.contains("private/local"))),
        "expected SSRF private-IP block error, got {errs:?}"
    );

    shutdown.store(true, Ordering::Relaxed);
    let _ = handle.join();
}

#[test]
fn redirect_loop_terminates_cleanly() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loop server");
    let port = listener.local_addr().unwrap().port();
    let stop = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&stop);
    listener.set_nonblocking(true).unwrap();

    let handle = thread::spawn(move || {
        while !flag.load(Ordering::Relaxed) {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 1024];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let target = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/a");
                let loc = if target == "/a" { "/b" } else { "/a" };
                let resp = format!(
                    "HTTP/1.1 302 Found\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = stream.write_all(resp.as_bytes());
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }
    });

    let url = cairn_search::url::ParsedUrl::parse(&format!("http://127.0.0.1:{port}/a")).unwrap();
    let err =
        cairn_search::http_client::fetch(&url, &cairn_search::http_client::HttpConfig::default())
            .expect_err("redirect loop should fail");
    assert!(err.contains("redirect loop"), "unexpected error: {err}");

    stop.store(true, Ordering::Relaxed);
    let _ = handle.join();
}

#[test]
fn sitemap_discovery_and_conditional_get_304_skip_unchanged_pages() {
    let site = start_demo_site().expect("demo site should start");
    let mut engine = CairnEngine::new(None);
    let cfg = CrawlConfig {
        max_pages: 40,
        max_depth: 3,
        threads: 4,
        politeness_delay: Duration::from_millis(2),
        same_domain: true,
        respect_robots: true,
        discover_sitemaps: true,
        ..CrawlConfig::default()
    };

    let first = engine.crawl(std::slice::from_ref(&site.base_url), &cfg);
    assert!(first.pages_indexed >= 8);
    assert!(
        first.sitemap_urls_found >= 1,
        "expected robots.txt/sitemap.xml URLs discovered, got {}",
        first.sitemap_urls_found
    );
    assert!(
        engine.index.docs.values().any(|d| d.etag.is_some()),
        "expected ETag validators stored on indexed docs"
    );

    // Second crawl against unchanged demo site returns 304 Not Modified for the root + sitemap URLs
    // and re-indexes zero unchanged pages!
    let second = engine.crawl(std::slice::from_ref(&site.base_url), &cfg);
    assert!(
        second.not_modified_skipped >= 3,
        "expected conditional-GET 304 skips on recrawl, got {}",
        second.not_modified_skipped
    );
    assert_eq!(
        second.pages_indexed, 0,
        "no unchanged pages should be re-indexed"
    );
}

#[test]
fn wal_replays_clicks_and_compacts_cleanly() {
    let state_path =
        std::env::temp_dir().join(format!("cairn_wal_int_{}.state", std::process::id()));
    let _ = std::fs::remove_file(&state_path);
    let _ = cairn_search::wal::clear_wal(&state_path);

    let mut engine = crawl_demo_engine();
    engine.state_path = Some(state_path.clone());
    let resp = engine.search("online learning", 5, true);
    let doc_id = resp.hits[0].doc_id;
    engine.save().unwrap(); // base snapshot includes query snapshot, clears WAL

    engine.record_click(resp.query_id, doc_id, 25.0).unwrap();
    assert!(engine.wal_bytes() > 0, "expected WAL file written on click");

    let reopened = CairnEngine::open(&state_path).expect("WAL replay open should succeed");
    assert_eq!(reopened.learner.total_clicks, 1);

    let reclaimed = reopened.compact().expect("compact should succeed");
    assert!(reclaimed > 0);
    assert_eq!(reopened.wal_bytes(), 0);

    let _ = std::fs::remove_file(&state_path);
    let _ = cairn_search::wal::clear_wal(&state_path);
}

#[test]
fn api_suggest_instant_answers_and_security_headers() {
    let engine = Arc::new(Mutex::new(crawl_demo_engine()));
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind api listener");
    let port = listener.local_addr().unwrap().port();
    let shutdown = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&shutdown);
    let srv_engine = Arc::clone(&engine);

    let handle = thread::spawn(move || {
        let _ = server::serve_on_listener(listener, srv_engine, Some(flag));
    });

    let (code, headers, body) = send_raw_http_full(
        port,
        "GET /api/suggest?q=2%2B2*10 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(code, 200);
    assert!(headers.contains("X-Content-Type-Options: nosniff"));
    assert!(headers.contains("Content-Security-Policy: default-src 'none'"));
    let parsed = Json::parse(&body).unwrap();
    assert_eq!(
        parsed
            .get("instant_answer")
            .unwrap()
            .get("result")
            .unwrap()
            .as_str(),
        Some("22")
    );

    let (_, _, auto_body) = send_raw_http_full(
        port,
        "GET /api/suggest?q=cra&limit=5 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    );
    let auto_parsed = Json::parse(&auto_body).unwrap();
    let suggs = auto_parsed.get("suggestions").unwrap().as_array().unwrap();
    assert!(!suggs.is_empty());

    shutdown.store(true, Ordering::Relaxed);
    let _ = handle.join();
}

#[test]
fn ingest_live_results_preserves_existing_anchors() {
    let site = start_demo_site().expect("demo site");
    let mut engine = CairnEngine::new(None);
    let cfg = CrawlConfig {
        max_pages: 15,
        max_depth: 3,
        threads: 4,
        politeness_delay: Duration::from_millis(2),
        ..CrawlConfig::default()
    };
    engine.crawl(std::slice::from_ref(&site.base_url), &cfg);

    let anchors_before: Vec<(u32, Vec<String>)> = engine
        .index
        .docs
        .values()
        .filter(|d| !d.incoming_anchors.is_empty())
        .map(|d| (d.id, d.incoming_anchors.clone()))
        .collect();
    assert!(
        !anchors_before.is_empty(),
        "crawled demo site should have incoming anchors"
    );

    let live = vec![cairn_search::LiveSearchResult {
        url: "https://example.org/fresh-guide".to_string(),
        title: "Fresh Rust Guide".to_string(),
        snippet: "Practical overview of safe systems code in Rust.".to_string(),
        source: "ddg",
    }];
    assert_eq!(engine.ingest_live_results(&live), 1);

    for (doc_id, expected) in anchors_before {
        let actual = &engine.index.docs[&doc_id].incoming_anchors;
        assert_eq!(
            actual, &expected,
            "doc {doc_id} incoming anchors must be preserved"
        );
    }
    let resp = engine.search("fresh rust guide", 5, true);
    assert!(
        resp.hits
            .iter()
            .any(|h| h.url == "https://example.org/fresh-guide")
    );
}

#[test]
fn wal_replays_upsert_doc_and_compacts_cleanly() {
    let state_path =
        std::env::temp_dir().join(format!("cairn_upsert_wal_{}.state", std::process::id()));
    let _ = std::fs::remove_file(&state_path);
    let _ = cairn_search::wal::clear_wal(&state_path);

    let mut engine = CairnEngine::new(Some(state_path.clone()));
    engine.save().unwrap();
    assert_eq!(engine.wal_bytes(), 0);

    let live = vec![cairn_search::LiveSearchResult {
        url: "https://example.org/wal-upsert-demo".to_string(),
        title: "Durable UpsertDoc Demo".to_string(),
        snippet: "Incremental document writes avoid rewriting full snapshots.".to_string(),
        source: "ddg",
    }];
    assert_eq!(engine.ingest_live_results(&live), 1);
    assert!(
        engine.wal_bytes() > 0,
        "ingest_live_results should append UpsertDoc WAL"
    );

    // Reopen without calling save(): the live doc must survive purely via WAL replay.
    let mut reopened = CairnEngine::open(&state_path).expect("reopen with UpsertDoc WAL");
    let resp = reopened.search("durable upsertdoc", 5, true);
    assert!(
        resp.hits
            .iter()
            .any(|h| h.url == "https://example.org/wal-upsert-demo"),
        "UpsertDoc WAL entry must be searchable after reopen"
    );

    let reclaimed = reopened.compact().expect("compact after UpsertDoc WAL");
    assert!(reclaimed > 0);
    assert_eq!(reopened.wal_bytes(), 0);

    let mut post_compact = CairnEngine::open(&state_path).expect("reopen after compaction");
    let resp2 = post_compact.search("durable upsertdoc", 5, true);
    assert!(
        resp2
            .hits
            .iter()
            .any(|h| h.url == "https://example.org/wal-upsert-demo")
    );

    let _ = std::fs::remove_file(&state_path);
    let _ = cairn_search::wal::clear_wal(&state_path);
}

fn send_raw_http(port: u16, request: &str) -> String {
    send_raw_http_full(port, request).2
}

fn send_raw_http_full(port: u16, request: &str) -> (u16, String, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect to api server");
    stream.write_all(request.as_bytes()).unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let (headers, body) = raw
        .split_once("\r\n\r\n")
        .map(|(h, b)| (h.to_string(), b.to_string()))
        .unwrap_or((String::new(), raw));
    let status = headers
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (status, headers, body)
}
