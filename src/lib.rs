#![forbid(unsafe_code)]
//! Cairn — a zero-dependency, self-improving web search engine written in 100% safe Rust.

pub mod crawler;
pub mod demo;
pub mod engine;
pub mod html;
pub mod http_client;
pub mod index;
pub mod json;
pub mod learning;
pub mod robots;
pub mod server;
pub mod storage;
pub mod text;
pub mod url;

pub use crawler::{CrawlConfig, CrawlReport, CrawledPage};
pub use engine::{CairnEngine, SearchHit, SearchResponse};
pub use index::{DocId, Document, SearchIndex};
pub use json::Json;
pub use learning::{FeedbackOutcome, LearningEngine, RankFeatures, FEATURE_NAMES};
