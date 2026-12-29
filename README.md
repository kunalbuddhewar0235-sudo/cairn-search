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

## Toolchain & TLS Modes

- Pinned via `rust-toolchain.toml` to `channel = "beta"` (tested on `rustc 1.102.0-beta.3`).
- `#![forbid(unsafe_code)]` is enforced on both the library and binary crates.
- **Default build (`cargo build`)**: **zero external crates** in `[dependencies]`; plain `http://` uses `std::net::TcpStream` directly, and `https://` uses a deadline-enforced system `openssl s_client -verify_return_error` pipe.
- **Built-in TLS (`--features rustls-tls`)**: Enables `rustls` (`aws-lc-rs`, `prefer-post-quantum`) + `webpki-roots` TLS 1.3/1.2 with strict root certificate verification and **zero OpenSSL dependency**.

## Quick Start

```bash
# Run zero-dependency tests on Rust beta
cargo test --all-targets

# Build & run with built-in pure-Rust TLS (no OpenSSL required)
cargo build --release --features rustls-tls

# Crawl the embedded local multi-page demo web and watch ranking adapt after feedback
cargo run --release -- demo

# Search with operators ("phrase", -exclude, OR, site:, inurl:, intitle:, filetype:, prefix*)
cargo run --release -- explain "\"online learning\" site:127.0.0.1"

# Instant calculator & unit converter answers
cargo run --release -- answer "10 km to mi"
cargo run --release -- suggest "cra"

# Give click feedback (persisted in O(1) via checksummed append-only WAL)
cargo run --release -- click 1 2 --rank --dwell 35

# Compact WAL into the atomic binary snapshot
cargo run --release -- compact

# Launch interactive search/crawl/learn REPL
cargo run --release -- repl
```

## HTTP JSON API

Start the server with `cargo run --release --features rustls-tls -- serve --addr 127.0.0.1:8080` (bounded 16-worker pool, per-IP token-bucket rate limiter, `405 Method Not Allowed` with `Allow` headers, chunked POST bodies, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `CSP: default-src 'none'`, and lock-free snapshot writes):

- When bound to a non-loopback address, `/api/crawl` automatically blocks loopback, RFC 1918 private, link-local, multicast, and CGNAT IPs (checked after DNS resolution).
- Set `CAIRN_API_TOKEN=<token>` to require `Authorization: Bearer <token>` on mutating endpoints (`/api/feedback/*`, `/api/crawl`, `/api/compact`, `/api/save`, `/api/reset-learning`).

| Method & Path | Description |
| --- | --- |
| `GET /` or `GET /api/health` | Engine metadata, version, TLS backend & routes |
| `GET /api/search?q=...&limit=10&explain=true&adapt=true` | Ranked hits (full operator suite), instant answers, surface-word expanded terms, BK-tree spelling suggestions, related queries, and feature contributions |
| `GET /api/suggest?q=<prefix>&limit=6` | Sub-millisecond autocomplete & instant math/unit answers |
| `POST /api/feedback/click` | `{"query_id": 1, "doc_id": 4, "dwell_secs": 30}` (O(1) WAL append; rejects negative/non-finite dwell; deduplicates per query) |
| `POST /api/feedback/rate` | `{"query_id": 1, "doc_id": 4, "rating": 1}` (`1` or `-1`; O(1) WAL append) |
| `POST /api/crawl` | `{"seeds": ["https://..."], "max_pages": 40, "max_depth": 2, "same_domain": true}` (XML sitemap discovery + conditional-GET `304 Not Modified` skips) |
| `GET /api/stats` | Index metrics, WAL byte size, TLS backend, `mean_reciprocal_rank`, `recent_mrr`, `avg_click_rank`, learned LTR weight deltas, PageRank leaders, term associations, reformulations |
| `GET /api/doc/<id>` | Indexed document metadata, `etag`/`last_modified`, and feedback counters |
| `POST /api/compact` | Compact companion `.wal` log into the base binary snapshot |
| `POST /api/save` | Flush binary snapshot atomically to disk and clear WAL |
| `POST /api/reset-learning` | Reset learned weights & feedback while keeping crawled documents |

## Project Layout

- `src/text.rs` — tokenizer, stop words, stemmer, FNV-1a, SimHash-64, Levenshtein distance
- `src/url.rs` — URL parser, relative resolver, tracking-param stripping, canonicalizer, percent decoder
- `src/html.rs` — pure-Rust HTML extractor (`<base href>`, same-host `<link rel="canonical">`), entity decoder, snippet builder
- `src/robots.rs` — `robots.txt` parser with `Allow`/`Disallow`, wildcards, `$`, `Crawl-delay`, and `Sitemap:` directives
- `src/sitemap.rs` — pure-Rust XML `<urlset>` & `<sitemapindex>` parser and safe fetcher
- `src/http_client.rs` — HTTP/1.1 client with optional built-in `rustls` TLS 1.3/1.2, conditional GET (`ETag`/`If-Modified-Since`), chunked decoding, redirect-loop & HTTPS-downgrade guards, DNS-pinned SSRF blocking
- `src/crawler.rs` — multi-threaded polite crawler with sitemap seeding, `304 Not Modified` skips, adaptive priority queue, and 7-band exact LSH SimHash deduplication
- `src/spell.rs` — BK-tree metric tree + character trigram index for sub-millisecond fuzzy spelling & autocomplete
- `src/instant.rs` — safe recursive-descent calculator & unit converter
- `src/safety.rs` — URL scheme/punycode homograph inspector & per-IP token-bucket `RateLimiter`
- `src/index.rs` — incremental multi-field BM25F inverted index, full operator parser, Top-K retrieval, PageRank, surface-word mapping
- `src/learning.rs` — Bayesian CTR, dwell validation & tracking, pairwise logistic LTR, per-query click dedup, MRR metrics, strict reformulation hygiene, stale entry pruning
- `src/wal.rs` — checksummed append-only Write-Ahead Log (`CWAL1`) with torn-tail recovery
- `src/storage.rs` — versioned binary state codec (v4, reads v2/v3) with FNV-1a checksum, finite-float & bounded-length validation, and atomic rename
- `src/json.rs` — strict RFC 8259 JSON AST, parser (rejects `1e999`/leading zeros/deep nesting), and serializer
- `src/server.rs` — bounded-pool HTTP/1.1 JSON API server with rate limiting, security headers, 405 semantics, chunked POST decoding, SSRF guard, and optional Bearer auth
- `src/demo.rs` — embedded local hyperlinked HTML site with `/sitemap.xml` and `ETag`/`304` support
- `src/engine.rs` — `CairnEngine` orchestrator with candidate caching, Top-K partial sort, WAL replay & auto-compaction
- `src/main.rs` — CLI and interactive REPL
