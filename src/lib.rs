#![forbid(unsafe_code)]
//! Cairn — a fast, self-improving web search engine written in 100% safe Rust.

pub mod crawler;
pub mod demo;
pub mod engine;
pub mod html;
pub mod http_client;
pub mod index;
pub mod instant;
pub mod json;
pub mod learning;
pub mod live;
pub mod recurrent;
pub mod robots;
pub mod safety;
pub mod server;
pub mod sitemap;
pub mod spell;
pub mod storage;
pub mod text;
pub mod url;
pub mod wal;

pub use crawler::{CrawlConfig, CrawlReport, CrawledPage};
pub use engine::{CairnEngine, SearchHit, SearchResponse, SuggestResponse, tls_backend_name};
pub use index::{DocId, Document, ParsedQuery, SearchIndex};
pub use instant::{InstantAnswer, compute_instant_answer};
pub use json::Json;
pub use learning::{FEATURE_NAMES, FeedbackOutcome, LearningEngine, RankFeatures};
pub use live::{LiveSearchResult, live_keyword_search};
pub use recurrent::{DEFAULT_LOOPS, ElasticRecurrentRanker, MAX_LOOPS, MIN_LOOPS};
pub use safety::{RateLimiter, UrlSafetyReport, inspect_url_safety};
