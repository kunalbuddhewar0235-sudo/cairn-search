#![forbid(unsafe_code)]

use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cairn_search::crawler::CrawlConfig;
use cairn_search::demo::start_demo_site;
use cairn_search::engine::CairnEngine;
use cairn_search::learning::FEATURE_NAMES;
use cairn_search::server;

const DEFAULT_STATE_FILE: &str = "cairn.state";

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Err(err) = run(&args) {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return Ok(());
    }

    let (state_path, cmd_args) = extract_state_flag(args)?;
    let cmd = cmd_args.first().map(|s| s.as_str()).unwrap_or("help");
    let rest = if cmd_args.len() > 1 {
        &cmd_args[1..]
    } else {
        &[]
    };

    match cmd {
        "crawl" => cmd_crawl(state_path, rest),
        "search" => cmd_search(state_path, rest),
        "explain" => {
            let mut forwarded = rest.to_vec();
            forwarded.push("--explain".to_string());
            cmd_search(state_path, &forwarded)
        }
        "click" => cmd_click(state_path, rest),
        "rate" => cmd_rate(state_path, rest),
        "stats" => cmd_stats(state_path),
        "diagnose" => cmd_diagnose(state_path),
        "repair" => cmd_repair(state_path, rest),
        "reset-learning" => cmd_reset_learning(state_path),
        "compact" => {
            let eng = CairnEngine::open(&state_path)?;
            let reclaimed = eng.compact()?;
            println!(
                "Compacted WAL ({reclaimed} bytes reclaimed) into {}",
                state_path.display()
            );
            Ok(())
        }
        "suggest" => {
            let prefix = rest.join(" ");
            let eng = CairnEngine::open(&state_path)?;
            let resp = eng.autocomplete(&prefix, 8);
            if let Some(ans) = resp.instant_answer {
                println!(
                    "Instant [{}]: {} = {}",
                    ans.kind, ans.expression, ans.result
                );
            }
            for s in resp.suggestions {
                println!("  {s}");
            }
            Ok(())
        }
        "answer" => {
            let expr = rest.join(" ");
            match cairn_search::compute_instant_answer(&expr) {
                Some(ans) => println!("[{}] {} = {}", ans.kind, ans.expression, ans.result),
                None => println!("No instant answer for '{expr}'"),
            }
            Ok(())
        }
        "serve" => cmd_serve(state_path, rest),
        "demo" => cmd_demo(state_path, rest),
        "repl" => cmd_repl(state_path),
        "help" | "-h" | "--help" => {
            print_help();
            Ok(())
        }
        other => Err(format!(
            "unknown command '{other}'. Run 'cairn help' for usage."
        )),
    }
}

fn extract_state_flag(args: &[String]) -> Result<(PathBuf, Vec<String>), String> {
    let mut state = PathBuf::from(DEFAULT_STATE_FILE);
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--state" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "missing path after --state".to_string())?;
            state = PathBuf::from(val);
            i += 2;
        } else if let Some(val) = args[i].strip_prefix("--state=") {
            state = PathBuf::from(val);
            i += 1;
        } else {
            out.push(args[i].clone());
            i += 1;
        }
    }
    Ok((state, out))
}

fn cmd_crawl(state_path: PathBuf, args: &[String]) -> Result<(), String> {
    let mut seeds = Vec::new();
    let mut cfg = CrawlConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--max-pages" => {
                cfg.max_pages = parse_usize_flag(args, i, "--max-pages")?;
                i += 2;
            }
            "--max-depth" => {
                cfg.max_depth = parse_usize_flag(args, i, "--max-depth")?;
                i += 2;
            }
            "--threads" => {
                cfg.threads = parse_usize_flag(args, i, "--threads")?;
                i += 2;
            }
            "--delay-ms" => {
                let ms = parse_usize_flag(args, i, "--delay-ms")? as u64;
                cfg.politeness_delay = Duration::from_millis(ms);
                i += 2;
            }
            "--allow-external" => {
                cfg.same_domain = false;
                i += 1;
            }
            "--same-domain" => {
                cfg.same_domain = true;
                i += 1;
            }
            "--ignore-robots" => {
                cfg.respect_robots = false;
                i += 1;
            }
            "--no-tls" => {
                cfg.http.enable_openssl_tls = false;
                i += 1;
            }
            url => {
                seeds.push(url.to_string());
                i += 1;
            }
        }
    }
    if seeds.is_empty() {
        return Err("provide at least one seed URL to crawl".to_string());
    }
    if cfg.max_pages == 0 {
        return Err("--max-pages must be >= 1".to_string());
    }
    if cfg.threads == 0 {
        return Err("--threads must be >= 1".to_string());
    }

    let mut engine = CairnEngine::open(&state_path)?;
    let report = engine.crawl(&seeds, &cfg);
    engine.save()?;

    println!(
        "Crawled {} page(s) in {} ms (total index: {} docs, {} terms)",
        report.pages_indexed,
        report.elapsed_ms,
        engine.index.doc_count(),
        engine.index.term_count()
    );
    println!(
        "  failed: {} | robots blocked: {} | near-duplicates skipped: {}",
        report.pages_failed, report.robots_blocked, report.duplicates_skipped
    );
    for err in report.errors.iter().take(5) {
        eprintln!("  warn: {err}");
    }
    Ok(())
}

fn cmd_search(state_path: PathBuf, args: &[String]) -> Result<(), String> {
    let mut query_parts = Vec::new();
    let mut limit = 10usize;
    let mut explain = false;
    let mut adapt = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--limit" => {
                limit = parse_usize_flag(args, i, "--limit")?;
                i += 2;
            }
            "--explain" => {
                explain = true;
                i += 1;
            }
            "--no-adapt" => {
                adapt = false;
                i += 1;
            }
            part => {
                query_parts.push(part.to_string());
                i += 1;
            }
        }
    }

    let query = query_parts.join(" ");
    if query.trim().is_empty() {
        return Err("provide a non-empty search query".to_string());
    }

    let mut engine = CairnEngine::open(&state_path)?;
    let resp = engine.search(&query, limit, adapt);
    engine.save()?;
    print_search_response(&resp, explain);
    Ok(())
}

fn cmd_click(state_path: PathBuf, args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err(
            "usage: cairn click <query-id> <doc-id|rank> [--rank] [--dwell SECS]".to_string(),
        );
    }
    let query_id: u64 = args[0]
        .parse()
        .map_err(|_| format!("invalid query-id '{}'", args[0]))?;
    let target: u64 = args[1]
        .parse()
        .map_err(|_| format!("invalid target '{}'", args[1]))?;
    let mut dwell = 20.0_f64;
    let mut by_rank = false;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--dwell" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --dwell".to_string())?;
                dwell = raw
                    .parse::<f64>()
                    .map_err(|_| format!("invalid dwell seconds '{raw}'"))?;
                if !dwell.is_finite() || dwell < 0.0 {
                    return Err("--dwell must be a finite non-negative number".to_string());
                }
                i += 2;
            }
            "--rank" => {
                by_rank = true;
                i += 1;
            }
            other => return Err(format!("unknown click option '{other}'")),
        }
    }

    let mut engine = CairnEngine::open(&state_path)?;
    let out = if by_rank {
        engine.record_click_by_rank(query_id, target as usize, dwell)?
    } else {
        engine.record_click(query_id, target as u32, dwell)?
    };
    engine.save()?;
    if out.deduplicated {
        println!(
            "Click on doc #{} (query #{}) was already recorded (deduplicated), smoothed CTR = {:.3}",
            out.doc_id, out.query_id, out.new_query_doc_ctr
        );
    } else {
        println!(
            "Recorded click on doc #{} (query #{}): {} pairwise LTR update(s), {} term edge(s) updated, smoothed CTR = {:.3}",
            out.doc_id,
            out.query_id,
            out.pair_updates,
            out.associations_updated,
            out.new_query_doc_ctr
        );
    }
    Ok(())
}

fn cmd_rate(state_path: PathBuf, args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("usage: cairn rate <doc-id> <up|down> [--query-id ID]".to_string());
    }
    let doc_id: u32 = args[0]
        .parse()
        .map_err(|_| format!("invalid doc-id '{}'", args[0]))?;
    let rating = match args[1].to_ascii_lowercase().as_str() {
        "up" | "+1" | "1" | "good" => 1,
        "down" | "-1" | "0" | "bad" => -1,
        other => return Err(format!("expected 'up' or 'down', got '{other}'")),
    };
    let mut query_id = None;
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--query-id" {
            let raw = args
                .get(i + 1)
                .ok_or_else(|| "missing value after --query-id".to_string())?;
            query_id = Some(
                raw.parse::<u64>()
                    .map_err(|_| "invalid query-id".to_string())?,
            );
            i += 2;
        } else {
            return Err(format!("unknown rate option '{}'", args[i]));
        }
    }
    let mut engine = CairnEngine::open(&state_path)?;
    let out = engine.record_rating(query_id, doc_id, rating)?;
    engine.save()?;
    println!(
        "Recorded {} rating on doc #{}: {} pairwise update(s), {} term edge(s) updated",
        if rating > 0 { "positive" } else { "negative" },
        out.doc_id,
        out.pair_updates,
        out.associations_updated
    );
    Ok(())
}

fn cmd_stats(state_path: PathBuf) -> Result<(), String> {
    let engine = CairnEngine::open(&state_path)?;
    print_stats(&engine);
    Ok(())
}

fn cmd_reset_learning(state_path: PathBuf) -> Result<(), String> {
    let mut engine = CairnEngine::open(&state_path)?;
    engine.reset_learning();
    engine.save()?;
    println!("Reset learned weights, CTR statistics, and term associations (index preserved).");
    Ok(())
}

fn cmd_serve(state_path: PathBuf, args: &[String]) -> Result<(), String> {
    let mut addr = "127.0.0.1:8080".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--addr" => {
                addr = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --addr".to_string())?
                    .clone();
                i += 2;
            }
            other => return Err(format!("unknown serve option '{other}'")),
        }
    }

    let engine = Arc::new(Mutex::new(CairnEngine::open(&state_path)?));
    {
        let eng = engine.lock().unwrap_or_else(|e| e.into_inner());
        println!(
            "Cairn HTTP JSON API listening on http://{addr} ({} docs, {} terms, state: {})",
            eng.index.doc_count(),
            eng.index.term_count(),
            state_path.display()
        );
    }
    server::serve(&addr, engine, None)
}

fn cmd_demo(state_path: PathBuf, args: &[String]) -> Result<(), String> {
    let mut serve_addr: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--serve" => {
                serve_addr = Some(
                    args.get(i + 1)
                        .cloned()
                        .unwrap_or_else(|| "127.0.0.1:8080".to_string()),
                );
                i += 2;
            }
            other => return Err(format!("unknown demo option '{other}'")),
        }
    }

    let site = start_demo_site()?;
    println!("Started embedded local demo web at {}", site.base_url);

    let mut engine = CairnEngine::new(Some(state_path.clone()));
    let cfg = CrawlConfig {
        max_pages: 30,
        max_depth: 3,
        threads: 4,
        politeness_delay: Duration::from_millis(5),
        same_domain: true,
        respect_robots: true,
        ..CrawlConfig::default()
    };
    let report = engine.crawl(std::slice::from_ref(&site.base_url), &cfg);
    println!(
        "Crawled {} pages in {} ms (robots blocked: {}, near-duplicates skipped: {}, failed: {})",
        report.pages_indexed,
        report.elapsed_ms,
        report.robots_blocked,
        report.duplicates_skipped,
        report.pages_failed
    );

    println!("\n--- Initial search for 'rust ranking' (before feedback) ---");
    let before = engine.search("rust ranking", 5, true);
    print_search_response(&before, false);

    if let Some(target) = before
        .hits
        .iter()
        .find(|h| h.url.contains("online-ltr"))
        .cloned()
    {
        println!(
            "\nSimulating user selecting '{}' (doc #{}) 4 times with long dwell (35s)...",
            target.title, target.doc_id
        );
        for _ in 0..4 {
            let q = engine.search("rust ranking", 5, true);
            let _ = engine.record_click(q.query_id, target.doc_id, 35.0);
        }
        println!("\n--- Search for 'rust ranking' (after feedback) ---");
        let after = engine.search("rust ranking", 5, true);
        print_search_response(&after, true);
    }

    engine.save()?;
    println!(
        "\nSaved demo index & learned weights to {}",
        state_path.display()
    );

    if let Some(addr) = serve_addr {
        let shared = Arc::new(Mutex::new(engine));
        println!("Serving API on http://{addr} (Ctrl-C to exit)");
        server::serve(&addr, shared, None)?;
    }
    Ok(())
}

fn cmd_repl(state_path: PathBuf) -> Result<(), String> {
    let mut engine = CairnEngine::open(&state_path)?;
    let mut last_query_id: Option<u64> = None;
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    println!(
        "Cairn interactive REPL ({} docs, {} terms, state: {})",
        engine.index.doc_count(),
        engine.index.term_count(),
        state_path.display()
    );
    println!(
        "Commands: crawl <url> | search <q> | explain <q> | click <rank> [dwell_s] | rate <doc_id> <up|down> | stats | save | reset | demo | quit"
    );

    loop {
        print!("cairn> ");
        let _ = stdout.flush();
        let mut line = String::new();
        if stdin
            .lock()
            .read_line(&mut line)
            .map_err(|e| e.to_string())?
            == 0
        {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (cmd, arg) = match trimmed.split_once(char::is_whitespace) {
            Some((c, a)) => (c, a.trim()),
            None => (trimmed, ""),
        };

        match cmd {
            "quit" | "exit" => {
                engine.save()?;
                println!("Saved state to {}. Bye!", state_path.display());
                break;
            }
            "crawl" => {
                if arg.is_empty() {
                    println!("usage: crawl <url>");
                    continue;
                }
                let seeds: Vec<String> = arg.split_whitespace().map(|s| s.to_string()).collect();
                let report = engine.crawl(&seeds, &CrawlConfig::default());
                let _ = engine.save();
                println!(
                    "Crawled {} page(s) in {} ms (blocked: {}, dup: {}, failed: {})",
                    report.pages_indexed,
                    report.elapsed_ms,
                    report.robots_blocked,
                    report.duplicates_skipped,
                    report.pages_failed
                );
            }
            "search" | "s" => {
                if arg.is_empty() {
                    println!("usage: search <query>");
                    continue;
                }
                let resp = engine.search(arg, 8, true);
                last_query_id = Some(resp.query_id);
                print_search_response(&resp, false);
            }
            "explain" | "e" => {
                if arg.is_empty() {
                    println!("usage: explain <query>");
                    continue;
                }
                let resp = engine.search(arg, 8, true);
                last_query_id = Some(resp.query_id);
                print_search_response(&resp, true);
            }
            "click" | "c" => {
                let Some(qid) = last_query_id else {
                    println!("run a search first");
                    continue;
                };
                let parts: Vec<&str> = arg.split_whitespace().collect();
                let Some(rank_str) = parts.first() else {
                    println!("usage: click <rank> [dwell_secs]");
                    continue;
                };
                let Ok(rank) = rank_str.parse::<usize>() else {
                    println!("invalid rank '{rank_str}'");
                    continue;
                };
                let dwell = parts
                    .get(1)
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(25.0);
                match engine.record_click_by_rank(qid, rank, dwell) {
                    Ok(out) => {
                        let _ = engine.save();
                        println!(
                            "Learned from click on rank {rank} (doc #{}): {} LTR updates, {} term edges, CTR={:.3}",
                            out.doc_id,
                            out.pair_updates,
                            out.associations_updated,
                            out.new_query_doc_ctr
                        );
                    }
                    Err(e) => println!("error: {e}"),
                }
            }
            "rate" => {
                let parts: Vec<&str> = arg.split_whitespace().collect();
                if parts.len() < 2 {
                    println!("usage: rate <doc_id> <up|down>");
                    continue;
                }
                let Ok(doc_id) = parts[0].parse::<u32>() else {
                    println!("invalid doc_id");
                    continue;
                };
                let rating = if matches!(parts[1], "up" | "+1" | "1") {
                    1
                } else {
                    -1
                };
                match engine.record_rating(last_query_id, doc_id, rating) {
                    Ok(out) => {
                        let _ = engine.save();
                        println!(
                            "Recorded rating on doc #{}: {} LTR updates",
                            out.doc_id, out.pair_updates
                        );
                    }
                    Err(e) => println!("error: {e}"),
                }
            }
            "stats" => print_stats(&engine),
            "save" => match engine.save() {
                Ok(()) => println!("Saved state to {}", state_path.display()),
                Err(e) => println!("error: {e}"),
            },
            "reset" => {
                engine.reset_learning();
                let _ = engine.save();
                println!("Reset learned weights and feedback signals.");
            }
            "demo" => match start_demo_site() {
                Ok(site) => {
                    let cfg = CrawlConfig {
                        max_pages: 30,
                        max_depth: 3,
                        threads: 4,
                        politeness_delay: Duration::from_millis(5),
                        ..CrawlConfig::default()
                    };
                    let report = engine.crawl(std::slice::from_ref(&site.base_url), &cfg);
                    let _ = engine.save();
                    println!(
                        "Crawled embedded demo site ({}): {} pages indexed, {} robots-blocked, {} near-dups skipped.",
                        site.base_url,
                        report.pages_indexed,
                        report.robots_blocked,
                        report.duplicates_skipped
                    );
                }
                Err(e) => println!("error: {e}"),
            },
            other => {
                // Treat unrecognized input directly as a search query for snappy REPL ergonomics.
                let full = if arg.is_empty() {
                    other.to_string()
                } else {
                    format!("{other} {arg}")
                };
                let resp = engine.search(&full, 8, true);
                last_query_id = Some(resp.query_id);
                print_search_response(&resp, false);
            }
        }
    }
    Ok(())
}

fn print_search_response(resp: &cairn_search::SearchResponse, explain: bool) {
    println!(
        "Query #{} | '{}' | {} match(es) | mode: {}",
        resp.query_id,
        resp.query,
        resp.total_matches,
        if resp.adapted { "adaptive" } else { "baseline" }
    );
    if let Some(ans) = &resp.instant_answer {
        println!(
            "  Instant Answer [{}]: {} = {}",
            ans.kind, ans.expression, ans.result
        );
    }
    if !resp.expanded_terms.is_empty() {
        let formatted: Vec<String> = resp
            .expanded_terms
            .iter()
            .map(|(t, w)| format!("{t} ({w:.2})"))
            .collect();
        println!("  Expanded terms: {}", formatted.join(", "));
    }
    if !resp.spell_suggestions.is_empty() {
        let formatted: Vec<String> = resp
            .spell_suggestions
            .iter()
            .map(|(o, s)| format!("{o} -> {s}"))
            .collect();
        println!("  Did you mean: {}", formatted.join(", "));
    }
    if !resp.related_queries.is_empty() {
        println!("  Related queries: {}", resp.related_queries.join(" | "));
    }
    if resp.hits.is_empty() {
        println!("  (no results)");
        return;
    }
    for hit in &resp.hits {
        println!(
            "\n[{}] {} (doc #{}, score={:.3}, pr={:.2}, ctr={:.2})",
            hit.rank, hit.title, hit.doc_id, hit.score, hit.pagerank, hit.query_doc_ctr
        );
        println!("    {}", hit.url);
        println!("    {}", hit.snippet);
        if explain {
            let mut top: Vec<(&str, f64, f64)> = (0..FEATURE_NAMES.len())
                .map(|i| (FEATURE_NAMES[i], hit.features.0[i], hit.contributions[i]))
                .filter(|(_, _, c)| c.abs() > 0.005)
                .collect();
            top.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
            let parts: Vec<String> = top
                .iter()
                .take(6)
                .map(|(name, val, contrib)| format!("{name}={val:.2}({contrib:+.2})"))
                .collect();
            println!("    why: {}", parts.join(" "));
        }
    }
}

fn print_stats(engine: &CairnEngine) {
    println!("=== Cairn Search Engine Stats ===");
    println!(
        "Index: {} docs | {} unique stems | {} raw vocab words",
        engine.index.doc_count(),
        engine.index.term_count(),
        engine.index.vocab.len()
    );
    println!(
        "Feedback: {} searches | {} clicks | {} ratings | {} pairwise LTR updates",
        engine.learner.total_searches,
        engine.learner.total_clicks,
        engine.learner.total_ratings,
        engine.learner.total_ltr_updates
    );
    println!(
        "Quality: MRR={:.3} | recent MRR={:.3} | avg click rank={:.2} | WAL: {} bytes",
        engine.learner.mean_reciprocal_rank(),
        engine.learner.recent_mrr(),
        engine.learner.avg_click_rank(),
        engine.wal_bytes()
    );
    println!("TLS: {}", cairn_search::tls_backend_name());
    println!("\nLearned Ranking Weights (initial -> current [delta]):");
    for i in 0..FEATURE_NAMES.len() {
        let init = engine.learner.initial_weights[i];
        let curr = engine.learner.weights[i];
        println!(
            "  {:<20} {:>5.3} -> {:>5.3} [{:+.3}]",
            FEATURE_NAMES[i],
            init,
            curr,
            curr - init
        );
    }
    let assocs = engine.learner.top_associations(8);
    if !assocs.is_empty() {
        println!("\nTop Learned Term Associations:");
        for (src, dst, w) in assocs {
            println!(
                "  {} -> {} ({w:.2})",
                engine.index.display_word(&src),
                engine.index.display_word(&dst)
            );
        }
    }
    let top_pr = engine.index.top_pagerank(5);
    if !top_pr.is_empty() {
        println!("\nTop Pages by PageRank:");
        for doc in top_pr {
            println!("  pr={:.2}  {} ({})", doc.pagerank, doc.title, doc.url);
        }
    }
}

fn cmd_diagnose(state_path: PathBuf) -> Result<(), String> {
    let eng = CairnEngine::open(&state_path)?;
    let d = eng.diagnose();
    println!("Cairn State Diagnostics: {}", state_path.display());
    println!(
        "  snapshot_version: {:?} (latest: {})",
        d.snapshot_version, d.latest_version
    );
    println!(
        "  docs: total={} crawled={} legacy_unknown={} live_snapshot={} suspect_short_legacy={}",
        d.total_docs,
        d.crawled_docs,
        d.legacy_unknown_docs,
        d.live_snapshot_docs,
        d.suspect_short_legacy_docs
    );
    println!(
        "  wal: records={} bytes={} corrupt_tail={}",
        d.wal_records, d.wal_bytes, d.wal_has_corrupt_tail
    );
    println!(
        "  learning: term_associations={} reformulations={} linear_healthy={} recurrent_healthy={}",
        d.term_associations,
        d.reformulations,
        d.linear_weights_healthy,
        d.recurrent_weights_healthy
    );
    println!("  live_cache_queries: {}", d.live_cache_queries);
    Ok(())
}

fn cmd_repair(state_path: PathBuf, args: &[String]) -> Result<(), String> {
    let drop_legacy = args.iter().any(|a| a == "--drop-legacy");
    let drop_live = args.iter().any(|a| a == "--drop-live-snapshots");
    let reset_learning = args.iter().any(|a| a == "--reset-learning");
    let mut eng = CairnEngine::open(&state_path)?;
    let report = eng.repair_index(drop_legacy, drop_live, reset_learning)?;
    println!("Repair complete for {}", state_path.display());
    if let Some(bak) = report.backup_path {
        println!("  backup: {}", bak.display());
    }
    println!(
        "  removed_legacy={} removed_live_snapshots={} remaining_docs={} learning_reset={}",
        report.removed_legacy,
        report.removed_live_snapshots,
        report.remaining_docs,
        report.learning_reset
    );
    Ok(())
}

fn parse_usize_flag(args: &[String], idx: usize, name: &str) -> Result<usize, String> {
    let raw = args
        .get(idx + 1)
        .ok_or_else(|| format!("missing integer value after {name}"))?;
    raw.parse::<usize>()
        .map_err(|_| format!("invalid integer '{raw}' for {name}"))
}

fn print_help() {
    println!(
        "cairn {} — self-improving web search engine (100% safe pure Rust)\n\n\
USAGE:\n  \
  cairn [--state PATH] <COMMAND> [OPTIONS]\n\n\
COMMANDS:\n  \
  demo [--serve ADDR]              Crawl embedded local web, show before/after self-improvement\n  \
  crawl <url...> [options]         Crawl web pages (--max-pages N --max-depth D --threads T --delay-ms MS --allow-external --ignore-robots --no-tls)\n  \
  search <query> [options]         Search indexed pages (--limit K --explain --no-adapt)\n  \
  explain <query>                  Search with per-feature ranking breakdown\n  \
  click <query-id> <doc-id|rank>   Record click feedback (--rank --dwell SECS)\n  \
  rate <doc-id> <up|down>          Record explicit vote (--query-id ID)\n  \
  stats                            Show index stats, learned LTR weights, associations & PageRank\n  \
  diagnose                         Inspect provenance, legacy live contamination, WAL & weight health\n  \
  repair [options]                 Back up and rebuild (--drop-legacy --drop-live-snapshots --reset-learning)\n  \
  serve [--addr 127.0.0.1:8080]    Run pure-Rust HTTP/1.1 JSON API server\n  \
  repl                             Launch interactive search/crawl/learn shell\n  \
  reset-learning                   Reset learned weights & click stats (keep crawled index)",
        env!("CARGO_PKG_VERSION")
    );
}
