# Cairn Search

A self-improving web search engine written in **100% safe, zero-dependency Rust** on the **Rust beta** toolchain (`edition = "2024"`, `#![forbid(unsafe_code)]`).

Every module — HTTP/1.1 client, `robots.txt` engine, concurrent polite web crawler, HTML parser, multi-field BM25F inverted index, PageRank, online Learning-to-Rank, query expansion, binary persistence, JSON parser/serializer, HTTP API server, and interactive CLI/REPL — uses only the Rust standard library.

## How Cairn Improves the More You Use It

Cairn combines five feedback loops that run continuously as you search:

1. **Time-Decayed Bayesian CTR & Dwell Tracking**: Tracks impressions, clicks, skips, reading dwell duration, and explicit ratings per `(query_signature, doc_id)` and globally, decaying stale signals over a 30-day half-life so shifting preferences adapt naturally.
2. **Online Pairwise Learning-to-Rank (RankNet-style Logistic SGD)**: Every query-document pair produces a 12-dimensional interpretable feature vector (`bm25f`, `phrase_proximity`, `title_coverage`, `anchor_match`, `pagerank`, `query_doc_ctr`, `doc_global_quality`, `dwell_quality`, `recency_freshness`, `semantic_boost`, `url_depth_score`, `exploration_bonus`). Clicking a lower-ranked result (or rating up/down) creates pairwise preference updates against skipped higher-ranked results, optimizing feature weights online with L2 regularization toward conservative priors.
3. **Click-Driven Term-Association Graph & Soft Query Expansion**: Clicking a document strengthens weighted edges from query stems to the document's title and heading stems. Future searches automatically surface expanded terms and boost semantically associated pages.
4. **Session Query Reformulation Learning**: Consecutive queries issued within a 5-minute window build query-to-query reformulation edges (`related_queries`) and bridge vocabulary terms automatically.
5. **Adaptive Crawl Prioritization**: High-CTR and positively rated URLs earn elevated frontier priority during subsequent crawls, feeding search quality back into the crawler.

## Toolchain & Zero-Dependency Notes

- Pinned via `rust-toolchain.toml` to `channel = "beta"` (tested on `rustc 1.102.0-beta.3`).
- `Cargo.toml` has **zero external crates** in `[dependencies]`.
- `#![forbid(unsafe_code)]` is enforced on both the library and binary crates.
- **TLS Note for `https://` URLs**: Plain `http://` requests use `std::net::TcpStream` directly. Because Rust's standard library does not include a TLS stack, `https://` crawling optionally pipes raw HTTP/1.1 bytes through the system `openssl s_client -verify_return_error` binary (strict certificate verification enabled; pass `--no-tls` to disable). All HTTP/1.1 framing, chunked decoding, headers, and redirects remain 100% pure Rust.

## Quick Start

```bash
# Run tests on Rust beta
cargo test

# Crawl the embedded local multi-page demo web and watch ranking adapt after feedback
cargo run --release -- demo

# Start the embedded demo AND expose the HTTP JSON API server
cargo run --release -- demo --serve 127.0.0.1:8080

# Crawl a real website (respects robots.txt, throttles per host, skips SimHash duplicates)
cargo run --release -- crawl http://example.com --max-pages 50 --max-depth 2 --threads 4

# Search with per-feature score breakdown
cargo run --release -- explain "rust async ranking"

# Give click feedback (persisted across CLI runs)
cargo run --release -- click 1 2 --rank --dwell 35

# Inspect learned weights, top term associations, and PageRank hubs
cargo run --release -- stats

# Launch interactive search/crawl/learn REPL
cargo run --release -- repl
```

## HTTP JSON API

Start the server with `cargo run --release -- serve --addr 127.0.0.1:8080`:

| Method & Path | Description |
| --- | --- |
| `GET /` or `GET /api/health` | Engine metadata & available routes |
| `GET /api/search?q=...&limit=10&explain=true&adapt=true` | Ranked search hits, expanded terms, spelling suggestions, related queries, and optional feature contributions |
| `POST /api/feedback/click` | `{"query_id": 1, "doc_id": 4, "dwell_secs": 30}` (or `"rank"` instead of `"doc_id"`) |
| `POST /api/feedback/rate` | `{"query_id": 1, "doc_id": 4, "rating": 1}` (`1` or `-1`) |
| `POST /api/crawl` | `{"seeds": ["http://..."], "max_pages": 40, "max_depth": 2, "same_domain": true}` |
| `GET /api/stats` | Index metrics, learned LTR weight deltas, PageRank leaders, term associations, reformulations |
| `GET /api/doc/<id>` | Indexed document metadata and feedback counters |
| `POST /api/save` | Flush binary state atomically to disk |
| `POST /api/reset-learning` | Reset learned weights & feedback while keeping crawled documents |

## Project Layout

- `src/text.rs` — tokenizer, stop words, stemmer, FNV-1a, SimHash-64, Levenshtein distance
- `src/url.rs` — URL parser, relative resolver, canonicalizer, percent decoder
- `src/html.rs` — pure-Rust HTML extractor, entity decoder, snippet builder
- `src/robots.rs` — `robots.txt` parser with longest-match `Allow`/`Disallow`, wildcards, `$`, and `Crawl-delay`
- `src/http_client.rs` — pure-Rust HTTP/1.1 client with chunked decoding, redirects, and optional strict OpenSSL TLS pipe
- `src/crawler.rs` — multi-threaded polite crawler with adaptive priority queue and SimHash deduplication
- `src/index.rs` — multi-field BM25F inverted index, positional proximity, PageRank, spelling suggestions
- `src/learning.rs` — Bayesian CTR, dwell tracking, pairwise logistic LTR, term associations, reformulation graph
- `src/storage.rs` — versioned binary state codec with FNV-1a checksum and atomic rename
- `src/json.rs` — RFC 8259 JSON AST, parser, and serializer
- `src/server.rs` — multi-threaded pure-Rust HTTP/1.1 JSON API server
- `src/demo.rs` — embedded local hyperlinked HTML site for zero-internet demos and tests
- `src/engine.rs` — `CairnEngine` orchestrator
- `src/main.rs` — CLI and interactive REPL
