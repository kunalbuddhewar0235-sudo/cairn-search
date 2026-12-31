//! Embedded pure-Rust local demo web server for zero-internet crawling,
//! robots.txt verification, PageRank graphs, and live self-improvement testing.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

/// Handle to a running local demo web server. Stops cleanly on drop.
pub struct DemoSite {
    pub base_url: String,
    shutdown: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl Drop for DemoSite {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Spawn an interlinked multi-page HTML site on `127.0.0.1:0` (ephemeral port).
pub fn start_demo_site() -> Result<DemoSite, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("failed to bind demo site listener: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed to configure demo site listener: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("failed to get demo port: {e}"))?
        .port();
    let base_url = format!("http://127.0.0.1:{port}");
    let shutdown = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&shutdown);

    let handle = thread::spawn(move || {
        while !flag.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    thread::spawn(move || {
                        serve_demo_conn(stream);
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    Ok(DemoSite {
        base_url,
        shutdown,
        handle: Some(handle),
    })
}

fn serve_demo_conn(mut stream: TcpStream) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let mut buf = [0u8; 4096];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let req = String::from_utf8_lossy(&buf[..n]);
    let target = req
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("/");
    let path = target.split('?').next().unwrap_or("/");
    let if_none_match = req.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        if k.trim().eq_ignore_ascii_case("if-none-match") {
            Some(v.trim().to_string())
        } else {
            None
        }
    });

    if path == "/sitemap.xml" {
        let host_hdr = req
            .lines()
            .find_map(|l| {
                let (k, v) = l.split_once(':')?;
                k.trim().eq_ignore_ascii_case("host").then(|| v.trim())
            })
            .unwrap_or("127.0.0.1");
        let xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>http://{host_hdr}/rust/practical-tips.html</loc><priority>0.9</priority></url>
  <url><loc>http://{host_hdr}/ranking/online-ltr.html</loc><priority>0.8</priority></url>
</urlset>"#
        );
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/xml; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{xml}",
            xml.len()
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
        return;
    }

    let etag = format!("\"demo-{}\"", cairn_etag(path));
    if path != "/robots.txt"
        && path != "/old-ranking"
        && if_none_match.as_deref() == Some(etag.as_str())
    {
        let resp =
            format!("HTTP/1.1 304 Not Modified\r\nETag: {etag}\r\nConnection: close\r\n\r\n");
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
        return;
    }

    let (status, ct, body) = match path {
        "/robots.txt" => (
            "200 OK",
            "text/plain; charset=utf-8",
            "User-agent: *\nDisallow: /private/\nCrawl-delay: 0.0\nSitemap: /sitemap.xml\n",
        ),
        "/old-ranking" => {
            let resp = "HTTP/1.1 301 Moved Permanently\r\nLocation: /ranking/bm25f.html\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(resp.as_bytes());
            return;
        }
        "/" | "/index.html" => (
            "200 OK",
            "text/html; charset=utf-8",
            r#"<!doctype html><html><head><title>Cairn Demo Web Hub</title>
            <meta name="description" content="Local hyperlinked web graph covering Rust, crawlers, ranking, and adaptive search.">
            </head><body>
            <h1>Rust Search Architecture</h1>
            <p>Explore how modern search engines crawl pages, build inverted indexes, and improve from feedback.</p>
            <ul>
              <li><a href="/ranking/bm25f.html">BM25F field weighted ranking</a></li>
              <li><a href="/ranking/online-ltr.html">Online learning to rank from clicks</a></li>
              <li><a href="/ranking/pagerank.html">PageRank link graph authority</a></li>
              <li><a href="/crawler/polite-crawling.html">Polite concurrent Rust web crawler</a></li>
              <li><a href="/crawler/robots-policy.html">Respecting robots.txt rules</a></li>
              <li><a href="/rust/zero-dependency.html">Zero dependency pure Rust systems</a></li>
              <li><a href="/rust/beta-toolchain.html">Rust beta compiler and edition 2024</a></li>
              <li><a href="/rust/concurrency-guide.html">Safe Rust concurrency guide</a></li>
              <li><a href="/old-ranking">Legacy redirect to BM25F</a></li>
              <li><a href="/private/secret.html">Private admin page</a></li>
            </ul>
            </body></html>"#,
        ),
        "/ranking/bm25f.html" => (
            "200 OK",
            "text/html; charset=utf-8",
            r#"<!doctype html><html><head><title>BM25F Field-Weighted Ranking</title>
            <meta name="description" content="How BM25F scores titles, headings, anchor text, URLs, and body terms.">
            </head><body>
            <h1>BM25F Relevance Scoring</h1>
            <p>BM25F improves classic BM25 search ranking by combining field weights across title, headings, incoming anchor text, URL segments, and body text.</p>
            <p>When paired with <a href="/ranking/online-ltr.html">online learning to rank</a> and <a href="/ranking/pagerank.html">PageRank authority</a>, BM25F forms a strong initial ranking baseline. Older mirror: <a href="/mirror/bm25f-copy.html">BM25F mirror</a>.</p>
            <a href="/">Back to hub</a>
            </body></html>"#,
        ),
        "/ranking/online-ltr.html" => (
            "200 OK",
            "text/html; charset=utf-8",
            r#"<!doctype html><html><head><title>Online Learning to Rank</title>
            <meta name="description" content="Pairwise logistic RankNet updates that improve search results after every click.">
            </head><body>
            <h1>Self-Improving Search Ranking</h1>
            <p>Online learning to rank updates feature weights after every user click, dwell duration, and explicit rating. Skipped higher results act as implicit negative feedback.</p>
            <p>It also feeds a term association graph for automatic query expansion and links back to <a href="/ranking/bm25f.html">BM25F ranking</a> and <a href="/rust/zero-dependency.html">pure Rust math</a>.</p>
            <a href="/ranking/query-expansion.html">Query expansion and reformulation</a>
            </body></html>"#,
        ),
        "/ranking/query-expansion.html" => (
            "200 OK",
            "text/html; charset=utf-8",
            r#"<!doctype html><html><head><title>Query Expansion &amp; Reformulation</title>
            <meta name="description" content="Co-occurrence graphs turn user clicks into smarter search queries.">
            </head><body>
            <h1>Adaptive Query Expansion</h1>
            <p>Whenever a user searches and clicks a document, query terms strengthen edges to the clicked page title and headings. Over time, synonyms like neural, semantic, and associative reformulations emerge naturally.</p>
            <p>See also <a href="/ranking/online-ltr.html">online learning to rank</a> and <a href="/ranking/pagerank.html">PageRank</a>.</p>
            </body></html>"#,
        ),
        "/ranking/pagerank.html" => (
            "200 OK",
            "text/html; charset=utf-8",
            r#"<!doctype html><html><head><title>PageRank Link Graph Authority</title>
            <meta name="description" content="Iterative power-method PageRank computed over crawled web links.">
            </head><body>
            <h1>Web Graph Authority with PageRank</h1>
            <p>PageRank estimates the structural importance of every crawled web page by propagating link authority across outgoing hyperlinks with damping factor 0.85.</p>
            <p>Important hub pages referenced by many documents earn higher authority, complementing <a href="/ranking/bm25f.html">BM25F</a> and <a href="/crawler/polite-crawling.html">web crawling</a>.</p>
            </body></html>"#,
        ),
        "/crawler/polite-crawling.html" => (
            "200 OK",
            "text/html; charset=utf-8",
            r#"<!doctype html><html><head><title>Polite Concurrent Rust Web Crawler</title>
            <meta name="description" content="Multi-threaded HTTP/1.1 crawling with per-host throttling and adaptive frontier priority.">
            </head><body>
            <h1>Adaptive Web Crawling</h1>
            <p>A polite web crawler respects per-host crawl delays, parses robots.txt policies, deduplicates near-identical mirrors using SimHash, and prioritizes high-value pages learned from search clicks.</p>
            <p>Read <a href="/crawler/robots-policy.html">robots.txt compliance</a> and <a href="/rust/concurrency-guide.html">Rust thread pools</a>.</p>
            </body></html>"#,
        ),
        "/crawler/robots-policy.html" => (
            "200 OK",
            "text/html; charset=utf-8",
            r#"<!doctype html><html><head><title>Robots.txt Parsing &amp; Compliance</title>
            <meta name="description" content="Longest-match Allow and Disallow rules with Crawl-delay enforcement.">
            </head><body>
            <h1>Respecting Web Site Rules</h1>
            <p>Every origin is checked for robots.txt before fetching pages. Wildcards, end-of-path anchors, Allow overrides, and Crawl-delay directives prevent crawler abuse.</p>
            <p>Returns to <a href="/crawler/polite-crawling.html">polite crawling</a> and <a href="/ranking/pagerank.html">link graph hub</a>.</p>
            </body></html>"#,
        ),
        "/rust/zero-dependency.html" => (
            "200 OK",
            "text/html; charset=utf-8",
            r#"<!doctype html><html><head><title>Zero-Dependency Pure Rust Search</title>
            <meta name="description" content="Why building networking, HTML parsing, JSON, and ML using only Rust std is fast and auditable.">
            </head><body>
            <h1>100% Pure Rust Standard Library</h1>
            <p>Building a search engine with zero external crates eliminates supply-chain bloat, speeds up compilation, and keeps every byte of HTTP parsing, inverted indexing, and online learning transparent and safe.</p>
            <p>Combines cleanly with <a href="/rust/beta-toolchain.html">Rust beta</a> and <a href="/ranking/online-ltr.html">self-improving ranking</a>.</p>
            </body></html>"#,
        ),
        "/rust/beta-toolchain.html" => (
            "200 OK",
            "text/html; charset=utf-8",
            r#"<!doctype html><html><head><title>Rust Beta Toolchain &amp; Edition 2024</title>
            <meta name="description" content="Using rustup beta channel with strict forbid(unsafe_code) safety guarantees.">
            </head><body>
            <h1>Rust Beta Systems Programming</h1>
            <p>Rust beta previews upcoming compiler optimizations, diagnostics, and library improvements before stable release while maintaining memory safety guarantees without garbage collection.</p>
            <p>Pair with <a href="/rust/concurrency-guide.html">safe concurrency</a> and <a href="/rust/zero-dependency.html">pure Rust std architecture</a>.</p>
            </body></html>"#,
        ),
        "/rust/concurrency-guide.html" => (
            "200 OK",
            "text/html; charset=utf-8",
            r#"<!doctype html><html><head><title>Safe Rust Concurrency Guide</title>
            <meta name="description" content="Mutex, Condvar, Arc, and fearless multi-threaded crawler pipelines in Rust.">
            </head><body>
            <h1>Fearless Concurrency for Crawlers</h1>
            <p>Rust ownership rules prevent data races at compile time across multi-threaded web crawler workers and concurrent HTTP API request handlers.</p>
            <p>See <a href="/crawler/polite-crawling.html">concurrent crawler</a> and <a href="/ranking/pagerank.html">PageRank</a>.</p>
            </body></html>"#,
        ),
        "/rust/practical-tips.html" => (
            "200 OK",
            "text/html; charset=utf-8",
            r#"<!doctype html><html><head><title>Rust Search Performance Tuning</title>
            <meta name="description" content="Compact guide to tuning inverted indexes, ranking latency, and memory layout in Rust.">
            </head><body>
            <h1>Tuning Rust Search Engines</h1>
            <p>Careful allocation reuse, positional posting compression, and online ranking feedback keep Rust search query latency low while continuously adapting relevance.</p>
            </body></html>"#,
        ),
        // Duplicate body mirror of BM25F to demonstrate SimHash deduplication
        "/mirror/bm25f-copy.html" => (
            "200 OK",
            "text/html; charset=utf-8",
            r#"<!doctype html><html><head><title>BM25F Field-Weighted Ranking</title>
            </head><body>
            <h1>BM25F Relevance Scoring</h1>
            <p>BM25F improves classic BM25 search ranking by combining field weights across title, headings, incoming anchor text, URL segments, and body text.</p>
            <p>When paired with online learning to rank and PageRank authority, BM25F forms a strong initial ranking baseline.</p>
            </body></html>"#,
        ),
        "/private/secret.html" => (
            "200 OK",
            "text/html; charset=utf-8",
            "<html><head><title>Secret Admin Panel</title></head><body>Should be blocked by robots.txt!</body></html>",
        ),
        _ => (
            "404 Not Found",
            "text/html; charset=utf-8",
            "<html><head><title>Not Found</title></head><body>Page not found</body></html>",
        ),
    };

    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ct}\r\nETag: {etag}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn cairn_etag(path: &str) -> u32 {
    (crate::text::fnv1a_64(path.as_bytes()) & 0xffff_ffff) as u32
}
