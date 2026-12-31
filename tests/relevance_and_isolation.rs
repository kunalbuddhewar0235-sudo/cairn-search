//! Deterministic regression tests (Tests A–H) and IR evaluation metrics
//! (`Precision@5`, `Precision@10`, `MRR`, `nDCG@10`, contamination rate, latency)
//! proving query isolation, reformulation precision, expansion gating, Dory conditioning,
//! backup/migration/repair, and persistence across restarts.

use std::collections::HashSet;
use std::time::Instant;

use cairn_search::crawler::CrawledPage;
use cairn_search::engine::{CairnEngine, normalized_query_cache_key};
use cairn_search::index::DocProvenance;
use cairn_search::learning::{
    NUM_FEATURES, RankFeatures, is_genuine_reformulation, is_genuine_spelling_correction, unix_now,
};
use cairn_search::live::LiveSearchResult;
use cairn_search::storage::FORMAT_VERSION;
use cairn_search::text::fnv1a_64;

fn make_crawled(url: &str, title: &str, body: &str) -> CrawledPage {
    CrawledPage {
        url: url.to_string(),
        title: title.to_string(),
        description: body.chars().take(160).collect(),
        headings: title.to_string(),
        body: body.to_string(),
        links: Vec::new(),
        content_hash: fnv1a_64(body.as_bytes()),
        fetched_at: unix_now(),
        status: 200,
        depth: 0,
        etag: None,
        last_modified: None,
    }
}

fn precision_at_k(urls: &[String], rel: &HashSet<&str>, k: usize) -> f64 {
    let take = urls.iter().take(k).collect::<Vec<_>>();
    if take.is_empty() {
        return 0.0;
    }
    let hits = take.iter().filter(|u| rel.contains(u.as_str())).count();
    hits as f64 / k as f64
}

fn mrr(urls: &[String], rel: &HashSet<&str>) -> f64 {
    for (i, u) in urls.iter().enumerate() {
        if rel.contains(u.as_str()) {
            return 1.0 / (i + 1) as f64;
        }
    }
    0.0
}

fn ndcg_at_k(urls: &[String], rel: &HashSet<&str>, k: usize) -> f64 {
    let dcg: f64 = urls
        .iter()
        .take(k)
        .enumerate()
        .filter(|(_, u)| rel.contains(u.as_str()))
        .map(|(i, _)| 1.0 / ((i + 2) as f64).log2())
        .sum();
    let ideal_hits = rel.len().min(k);
    let idcg: f64 = (0..ideal_hits).map(|i| 1.0 / ((i + 2) as f64).log2()).sum();
    if idcg == 0.0 { 0.0 } else { dcg / idcg }
}

#[test]
fn test_a_cross_topic_live_isolation_no_contamination() {
    let mut eng = CairnEngine::new(None);
    // Crawled baseline corpus covering unrelated topics.
    for (url, title, body) in [
        (
            "https://ml.example/gradient-descent",
            "Gradient Descent Optimization Algorithms",
            "Machine learning algorithms optimize loss functions using gradient descent and backpropagation.",
        ),
        (
            "https://ml.example/random-forest",
            "Random Forest Classification",
            "Ensemble machine learning algorithms combine decision trees for classification and regression.",
        ),
        (
            "https://ml.example/svm",
            "Support Vector Machines",
            "Supervised machine learning algorithms separate classes with maximum-margin hyperplanes.",
        ),
    ] {
        eng.index.upsert_page(&make_crawled(url, title, body));
    }
    eng.index.finalize_graph(&[]);

    // Search 1: Android browser technology (sparse local -> live hits stored ONLY in live cache).
    let android_live = vec![
        LiveSearchResult {
            url: "https://android.example/webview-guide".into(),
            title: "Android Browser Technology Guide".into(),
            snippet: "Modern Android browser rendering architecture, sandboxing, and algorithms."
                .into(),
            source: "ddg",
        },
        LiveSearchResult {
            url: "https://android.example/gecko-engine".into(),
            title: "Mobile Android Browser Engines".into(),
            snippet: "Comparing mobile Android browser technology for privacy and speed.".into(),
            source: "bing",
        },
    ];
    let r1 = eng.apply_live_results_for_query(
        None,
        "android browser technology",
        &android_live,
        10,
        true,
    );
    assert!(r1.hits.iter().any(|h| h.url.contains("android.example")));
    assert_eq!(
        eng.index.doc_count(),
        3,
        "live SERP hits must NOT enter the permanent BM25F index"
    );

    // Click and dwell heavily on Android browser result.
    let ahit = r1
        .hits
        .iter()
        .find(|h| h.url == "https://android.example/webview-guide")
        .unwrap();
    eng.record_click(r1.query_id, ahit.doc_id, 90.0).unwrap();

    // Search 2: Unrelated topic (machine learning algorithms).
    let r2 = eng.search("machine learning algorithms", 10, true);
    let contaminated = r2
        .hits
        .iter()
        .filter(|h| h.url.contains("android.example"))
        .count();
    let contam_rate = contaminated as f64 / r2.hits.len().max(1) as f64;
    assert_eq!(
        contaminated, 0,
        "Android browser live results must NOT contaminate machine learning search (rate={contam_rate})"
    );
    assert!(r2.hits.iter().all(|h| h.url.contains("ml.example")));
}

#[test]
fn test_b_unrelated_queries_sharing_one_common_word_do_not_reformulate() {
    let mut learner = cairn_search::learning::LearningEngine::new();
    // Unsatisfied search 1 followed immediately by unrelated search sharing "guide" or "browser".
    let _ = learner.record_search(
        "android browser guide",
        vec![(1, RankFeatures([0.5; NUM_FEATURES]))],
    );
    let _ = learner.record_search(
        "machine learning guide",
        vec![(2, RankFeatures([0.5; NUM_FEATURES]))],
    );
    assert!(
        learner.reformulations.is_empty(),
        "sharing generic word 'guide' must not create a reformulation"
    );
    assert!(
        !is_genuine_reformulation(
            &["android".into(), "browser".into()],
            &["ios".into(), "browser".into()]
        ),
        "short unrelated queries sharing only one word must not merge"
    );
    assert!(
        is_genuine_reformulation(
            &["rust".into(), "crawler".into()],
            &["rust".into(), "web".into(), "crawler".into()]
        ) || is_genuine_reformulation(
            &["rust".into(), "async".into(), "crawler".into()],
            &[
                "rust".into(),
                "async".into(),
                "http".into(),
                "crawler".into()
            ]
        ),
        "genuine multi-term refinements must still be recognized"
    );
    assert!(is_genuine_spelling_correction(
        "rust crwaler",
        "rust crawler"
    ));
    assert!(!is_genuine_spelling_correction("cat", "dog"));
    assert!(!is_genuine_spelling_correction(
        "android browser",
        "machine learning"
    ));

    // Verify genuine reformulation IS recorded when Jaccard passes.
    let _ = learner.record_search(
        "rust async crawler",
        vec![(10, RankFeatures([0.5; NUM_FEATURES]))],
    );
    let _ = learner.record_search(
        "rust async http crawler",
        vec![(11, RankFeatures([0.6; NUM_FEATURES]))],
    );
    assert_eq!(learner.reformulations.len(), 1);
}

#[test]
fn test_c_expansion_only_unrelated_documents_are_excluded() {
    let mut eng = CairnEngine::new(None);
    eng.index.upsert_page(&make_crawled(
        "https://rust.example/parser",
        "Rust HTML Parser",
        "Building a fast safe Rust parser without unsafe code.",
    ));
    eng.index.upsert_page(&make_crawled(
        "https://pasta.example/carbonara",
        "Authentic Carbonara Recipe",
        "Cook spaghetti with eggs, pecorino cheese, and guanciale.",
    ));
    eng.index.finalize_graph(&[]);

    // Inject strong toxic term association rust -> carbonara / spaghetti.
    eng.learner
        .term_associations
        .entry("rust".to_string())
        .or_default()
        .insert("carbonara".to_string(), 8.0);
    eng.learner
        .term_associations
        .entry("parser".to_string())
        .or_default()
        .insert("carbonara".to_string(), 8.0);

    let resp = eng.search("rust parser", 10, true);
    assert!(
        resp.hits.iter().all(|h| !h.url.contains("pasta.example")),
        "expansion-only unrelated docs MUST NEVER enter final results"
    );
    assert_eq!(resp.hits.len(), 1);
    assert_eq!(resp.hits[0].url, "https://rust.example/parser");
    assert!(resp.hits[0].matched_terms >= 1);
    assert!(!resp.hits[0].original_terms_matched.is_empty());
}

#[test]
fn test_d_f_g_baseline_vs_adapted_learning_and_ir_metrics() {
    let mut eng = CairnEngine::new(None);
    let docs = [
        (
            "https://docs.example/bm25-generic",
            "Ranking Overview",
            "Ranking algorithms rank ranking items in search systems with ranking basics.",
        ),
        (
            "https://docs.example/bm25-best",
            "BM25F Search Ranking Deep Dive",
            "Detailed ranking algorithms guide covering BM25F field weights, NDCG, MRR, and search precision.",
        ),
        (
            "https://docs.example/ltr-guide",
            "Learning to Rank Systems",
            "Pairwise RankNet search ranking algorithms improve retrieval relevance with user clicks.",
        ),
        (
            "https://docs.example/other-1",
            "Search Tokenization",
            "Ranking starts after tokenization, stemming, and stopword removal in search engines.",
        ),
        (
            "https://docs.example/other-2",
            "Inverted Index Design",
            "Fast ranking queries rely on positional inverted indexes and BM25F postings.",
        ),
        (
            "https://docs.example/unrelated",
            "Gardening Soil Tips",
            "Compost, mulch, and irrigation help backyard vegetable gardens grow healthy tomatoes.",
        ),
    ];
    for (u, t, b) in docs {
        eng.index.upsert_page(&make_crawled(u, t, b));
    }
    eng.index.finalize_graph(&[]);

    let rel: HashSet<&str> = HashSet::from([
        "https://docs.example/bm25-best",
        "https://docs.example/ltr-guide",
    ]);

    // Test F: Baseline (adapt = false) stays strictly relevant to lexical BM25F.
    let t0 = Instant::now();
    let base = eng.search("search ranking algorithms", 10, false);
    let base_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let base_urls: Vec<String> = base.hits.iter().map(|h| h.url.clone()).collect();
    assert!(!base_urls.iter().any(|u| u.contains("unrelated")));
    let base_mrr = mrr(&base_urls, &rel);
    let base_ndcg = ndcg_at_k(&base_urls, &rel, 10);
    let base_p5 = precision_at_k(&base_urls, &rel, 5);
    let base_p10 = precision_at_k(&base_urls, &rel, 10);

    // Test D: Repeated relevant feedback improves ranking without drifting off topic.
    let target_doc = eng
        .index
        .url_to_id
        .get("https://docs.example/ltr-guide")
        .copied()
        .unwrap();
    for _ in 0..8 {
        let r = eng.search("search ranking algorithms", 10, true);
        let _ = eng.record_click(r.query_id, target_doc, 45.0);
    }

    // Test G: Adapted ranking improves target MRR/score while keeping zero contamination.
    let t1 = Instant::now();
    let adapted = eng.search("search ranking algorithms", 10, true);
    let adapt_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let adapt_urls: Vec<String> = adapted.hits.iter().map(|h| h.url.clone()).collect();
    assert!(!adapt_urls.iter().any(|u| u.contains("unrelated")));
    assert_eq!(adapt_urls[0], "https://docs.example/ltr-guide");

    // Verify recurrent delta stays strictly within bounded range.
    for h in &adapted.hits {
        assert!(
            h.recurrent_delta.abs() <= 0.90,
            "recurrent delta must remain bounded, got {}",
            h.recurrent_delta
        );
    }
    let adapt_mrr = mrr(&adapt_urls, &rel);
    let adapt_ndcg = ndcg_at_k(&adapt_urls, &rel, 10);
    assert!(adapt_mrr >= base_mrr && adapt_ndcg >= base_ndcg);
    assert!(base_p5 > 0.0 && base_p10 > 0.0);
    assert!(base_ms < 250.0 && adapt_ms < 250.0);

    // Ensure corrupted weights trigger automatic safe rollback without wiping index.
    eng.learner.weights[0] = f64::NAN;
    assert!(eng.learner.validate_or_rollback_weights());
    assert!(eng.learner.weights[0].is_finite());
    assert_eq!(eng.index.doc_count(), 6);
}

#[test]
fn test_e_rapid_consecutive_queries_keep_distinct_ids_and_cache_keys() {
    let mut eng = CairnEngine::new(None);
    let queries = [
        (
            "rust compiler borrow checker",
            "https://rust.example/borrow",
            "Rust Borrow Checker",
        ),
        (
            "italian espresso extraction",
            "https://coffee.example/espresso",
            "Espresso Extraction",
        ),
        (
            "orbital mechanics hohmann",
            "https://space.example/hohmann",
            "Hohmann Transfer",
        ),
    ];
    let mut qids = Vec::new();
    let mut keys = HashSet::new();
    for (q, url, title) in queries {
        let live = vec![LiveSearchResult {
            url: url.into(),
            title: title.into(),
            snippet: format!("Comprehensive overview of {q}."),
            source: "ddg",
        }];
        let r = eng.apply_live_results_for_query(None, q, &live, 5, true);
        qids.push(r.query_id);
        assert!(keys.insert(normalized_query_cache_key(q)));
        assert_eq!(r.hits.len(), 1);
        assert_eq!(r.hits[0].url, url);
    }
    assert!(qids[0] < qids[1] && qids[1] < qids[2]);
    // Re-checking cached query 1 returns ONLY query 1's cached live hits, never 2 or 3.
    let re = eng.search("rust compiler borrow checker", 5, true);
    assert_eq!(re.hits.len(), 1);
    assert_eq!(re.hits[0].url, "https://rust.example/borrow");
}

#[test]
fn test_h_persistence_provenance_backup_diagnostics_and_repair() {
    let state_path = std::env::temp_dir().join(format!(
        "cairn_isolation_persist_{}.state",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&state_path);
    let _ = std::fs::remove_file(format!("{}.wal", state_path.display()));

    let mut eng = CairnEngine::new(Some(state_path.clone()));
    eng.index.upsert_page(&make_crawled(
        "https://crawled.example/rust",
        "Rust Systems Guide",
        "Deep verified crawled article about Rust ownership, safety, and concurrency.",
    ));
    eng.index.finalize_graph(&[]);
    eng.cache_live_results(
        "temporary topic",
        &[LiveSearchResult {
            url: "https://temp.example/hit".into(),
            title: "Temporary Live Result".into(),
            snippet: "Should never survive into BM25F corpus after restart.".into(),
            source: "bing",
        }],
    );
    eng.ingest_live_results(&[LiveSearchResult {
        url: "https://legacy-live.example/old".into(),
        title: "Explicit Live Snapshot".into(),
        snippet: "Tagged as LiveSnapshot provenance.".into(),
        source: "ddg",
    }]);
    eng.save().unwrap();

    // Restart from disk: live cache is empty (isolated), provenance persists accurately.
    let mut reopened = CairnEngine::open(&state_path).unwrap();
    let diag = reopened.diagnose();
    assert_eq!(diag.snapshot_version, Some(FORMAT_VERSION));
    assert_eq!(diag.crawled_docs, 1);
    assert_eq!(diag.live_snapshot_docs, 1);
    assert_eq!(diag.live_cache_queries, 0);
    assert!(diag.linear_weights_healthy && diag.recurrent_weights_healthy);
    assert!(!diag.wal_has_corrupt_tail);

    // Search for cached-only temporary topic returns 0 hits after restart.
    assert!(reopened.search("temporary topic", 5, true).hits.is_empty());

    // Crawled doc vs LiveSnapshot provenance is preserved.
    let crawled_hit = reopened.search("rust ownership", 5, true);
    assert_eq!(crawled_hit.hits[0].provenance, DocProvenance::Crawled);

    // Explicit repair removes ONLY live snapshots while preserving crawled docs & learning.
    let rep = reopened.repair_index(false, true, false).unwrap();
    assert!(rep.backup_path.as_ref().is_some_and(|p| p.exists()));
    assert_eq!(rep.removed_live_snapshots, 1);
    assert_eq!(rep.remaining_docs, 1);
    assert!(!rep.learning_reset);

    // Clean up temp files.
    let _ = std::fs::remove_file(&state_path);
    let _ = std::fs::remove_file(format!("{}.wal", state_path.display()));
    if let Some(bak) = rep.backup_path {
        let _ = std::fs::remove_file(bak);
    }
}
