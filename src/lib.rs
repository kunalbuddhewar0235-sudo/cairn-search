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
pub use engine::{tls_backend_name, CairnEngine, SearchHit, SearchResponse, SuggestResponse};
pub use index::{DocId, Document, ParsedQuery, SearchIndex};
pub use instant::{compute_instant_answer, InstantAnswer};
pub use json::Json;
pub use learning::{FeedbackOutcome, LearningEngine, RankFeatures, FEATURE_NAMES};
pub use live::{live_keyword_search, LiveSearchResult};
pub use recurrent::{ElasticRecurrentRanker, DEFAULT_LOOPS, MAX_LOOPS, MIN_LOOPS};
pub use safety::{inspect_url_safety, RateLimiter, UrlSafetyReport};
