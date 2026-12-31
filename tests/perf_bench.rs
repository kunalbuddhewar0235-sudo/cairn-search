//! Reproducible performance benchmark for Cairn Search (Section 4L).
//! Run with: `cargo test --release --test perf_bench -- --nocapture`

use std::time::Instant;

use cairn_search::crawler::CrawledPage;
use cairn_search::engine::CairnEngine;
use cairn_search::index::DocProvenance;

fn build_corpus(engine: &mut CairnEngine, n_docs: usize) {
    let topics = [
        (
            "rust",
            "systems programming memory safety ownership borrowing compiler cargo",
        ),
        (
            "browser",
            "rendering layout flexbox grid painting compositing javascript dom",
        ),
        (
            "android",
            "arm64 native activity vulkan surface touch input lifecycle memory",
        ),
        (
            "search",
            "inverted index bm25f pagerank ranking retrieval stemmer tokenization",
        ),
        (
            "gaming",
            "webgl canvas frame pacing fps animation latency shader textures",
        ),
        (
            "security",
            "tls rustls cookies cors csp samesite httponly origin isolation",
        ),
        (
            "adblock",
            "filter easylist ublock tracker cosmetic domain regex allowlist",
        ),
        (
            "storage",
            "wal snapshot compaction caching etag persistence migration backup",
        ),
    ];
    for i in 0..n_docs {
        let (topic, words) = topics[i % topics.len()];
        let (topic2, words2) = topics[(i * 3 + 1) % topics.len()];
        let page = CrawledPage {
            url: format!("https://docs.example.test/{topic}/page-{i}"),
            title: format!("{topic} guide {i} with {topic2} notes"),
            description: format!("Technical overview of {topic} and {topic2} architecture #{i}."),
            headings: format!("{topic} overview {topic2} details benchmark {i}"),
            body: format!(
                "{words} {words2} document {i} detailed benchmark article covering {topic} performance tuning memory allocation caching indexing latency throughput and {topic2} reliability."
            ),
            links: Vec::new(),
            content_hash: i as u64 + 1,
            fetched_at: 1_700_000_000 + i as u64,
            status: 200,
            depth: 1,
            etag: None,
            last_modified: None,
        };
        engine
            .index
            .upsert_page_with_provenance(&page, DocProvenance::Crawled);
    }
    engine.index.finalize_graph(&[]);
}

fn percentile(sorted: &[u128], p: f64) -> u128 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[test]
fn bench_cairn_search_baseline_and_regression() {
    let n_docs = 600;
    let tmp = std::env::temp_dir().join(format!("cairn_search_perf_{}.state", std::process::id()));
    let _ = std::fs::remove_file(&tmp);

    let mut engine = CairnEngine::new(Some(tmp.clone()));
    let t_idx = Instant::now();
    build_corpus(&mut engine, n_docs);
    let idx_ms = t_idx.elapsed().as_secs_f64() * 1000.0;

    let queries = [
        "rust memory safety",
        "android arm64 vulkan",
        "browser layout flexbox",
        "bm25f pagerank inverted index",
        "tls cookies cors security",
        "easylist tracker adblock",
        "wal snapshot compaction",
        "webgl canvas fps gaming",
        "rust \"memory safety\"",
        "browser -gaming layout",
    ];

    // Measure local search latency (p50/p95/p99) across 100 queries (10 rounds x 10 queries).
    let mut latencies_us: Vec<u128> = Vec::with_capacity(100);
    let mut total_cands = 0usize;
    let t_throughput = Instant::now();
    for _round in 0..10 {
        for q in queries {
            let t0 = Instant::now();
            let resp = engine.search(q, 10, true);
            latencies_us.push(t0.elapsed().as_micros());
            total_cands += resp.total_matches;
            assert!(!resp.hits.is_empty(), "query '{q}' must return hits");
        }
    }
    let total_search_ms = t_throughput.elapsed().as_secs_f64() * 1000.0;
    let qps = 100.0 / (total_search_ms / 1000.0).max(1e-6);
    latencies_us.sort_unstable();
    let p50 = percentile(&latencies_us, 0.50);
    let p95 = percentile(&latencies_us, 0.95);
    let p99 = percentile(&latencies_us, 0.99);

    // Measure save + load latency.
    let t_save = Instant::now();
    engine.save().unwrap();
    let save_ms = t_save.elapsed().as_secs_f64() * 1000.0;
    let file_bytes = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);

    let t_load = Instant::now();
    let mut reloaded = CairnEngine::open(&tmp).unwrap();
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    // Measure doc update + removal cost (20 updates / 20 removals).
    let t_upd = Instant::now();
    for i in 0..20 {
        let p = CrawledPage {
            url: format!("https://docs.example.test/rust/page-{i}"),
            title: format!("Updated rust guide {i}"),
            description: "updated desc".to_string(),
            headings: "updated rust".to_string(),
            body: "rust updated ownership borrowing safety benchmark".to_string(),
            links: Vec::new(),
            content_hash: 9999 + i as u64,
            fetched_at: 1_700_009_000 + i as u64,
            status: 200,
            depth: 1,
            etag: None,
            last_modified: None,
        };
        reloaded
            .index
            .upsert_page_with_provenance(&p, DocProvenance::Crawled);
    }
    reloaded.index.finalize_incremental();
    let upd_ms = t_upd.elapsed().as_secs_f64() * 1000.0;

    let t_rem = Instant::now();
    for i in 0..20 {
        let u = format!("https://docs.example.test/rust/page-{i}");
        if let Some(id) = reloaded.index.url_to_id.get(&u).copied() {
            reloaded.index.remove_doc(id);
        }
    }
    let rem_ms = t_rem.elapsed().as_secs_f64() * 1000.0;

    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_file(tmp.with_extension("wal"));

    println!(
        "CAIRN_SEARCH_BENCH docs={n_docs} index_ms={idx_ms:.2} q_p50_us={p50} q_p95_us={p95} q_p99_us={p99} qps={qps:.1} avg_cands={:.1} save_ms={save_ms:.2} load_ms={load_ms:.2} state_bytes={file_bytes} update20_ms={upd_ms:.2} remove20_ms={rem_ms:.2}",
        total_cands as f64 / 100.0
    );
}
