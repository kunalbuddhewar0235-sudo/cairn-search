//! Text normalization, tokenization, lightweight stemming, stop-word filtering,
//! content fingerprinting (FNV-1a & SimHash-64), and Levenshtein edit distance.

use std::collections::HashSet;

/// A token extracted from text with its normalized stem and positional index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub raw: String,
    pub stem: String,
    pub position: usize,
}

/// Tokenize text into lowercase alphanumeric tokens, filtering stop words.
/// Preserves token positions (measured before stop-word removal so phrase spans remain accurate).
pub fn tokenize(input: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut pos = 0usize;

    let flush = |cur: &mut String, p: &mut usize, out: &mut Vec<Token>| {
        if cur.is_empty() {
            return;
        }
        let raw = std::mem::take(cur);
        let current_pos = *p;
        *p += 1;
        if raw.len() == 1 && !raw.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            return;
        }
        if is_stop_word(&raw) {
            return;
        }
        let stem = stem_word(&raw);
        if !stem.is_empty() {
            out.push(Token {
                raw,
                stem,
                position: current_pos,
            });
        }
    };

    for ch in input.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if (ch == '-' || ch == '_' || ch == '\'') && !current.is_empty() {
            // Split hyphenated/underscored identifiers so component words match directly,
            // and drop apostrophes inside contractions.
            if ch == '\'' {
                continue;
            }
            flush(&mut current, &mut pos, &mut tokens);
        } else {
            flush(&mut current, &mut pos, &mut tokens);
        }
    }
    flush(&mut current, &mut pos, &mut tokens);
    tokens
}

/// Extract unique normalized stems in order of first appearance.
pub fn unique_stems(input: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for tok in tokenize(input) {
        if seen.insert(tok.stem.clone()) {
            out.push(tok.stem);
        }
    }
    out
}

/// Canonical signature for a query so reorderings and stop words share feedback signals.
pub fn query_signature(query: &str) -> String {
    let mut stems = unique_stems(query);
    if stems.is_empty() {
        return query.trim().to_lowercase();
    }
    stems.sort();
    stems.join(" ")
}

/// Compact English stop-word filter.
pub fn is_stop_word(word: &str) -> bool {
    matches!(
        word,
        "a" | "an"
            | "and"
            | "are"
            | "as"
            | "at"
            | "be"
            | "been"
            | "being"
            | "but"
            | "by"
            | "can"
            | "could"
            | "did"
            | "do"
            | "does"
            | "for"
            | "from"
            | "had"
            | "has"
            | "have"
            | "he"
            | "her"
            | "here"
            | "him"
            | "his"
            | "how"
            | "if"
            | "in"
            | "into"
            | "is"
            | "it"
            | "its"
            | "just"
            | "me"
            | "more"
            | "my"
            | "no"
            | "not"
            | "of"
            | "on"
            | "or"
            | "our"
            | "out"
            | "she"
            | "should"
            | "so"
            | "some"
            | "such"
            | "than"
            | "that"
            | "the"
            | "their"
            | "them"
            | "then"
            | "there"
            | "these"
            | "they"
            | "this"
            | "those"
            | "to"
            | "too"
            | "up"
            | "us"
            | "very"
            | "was"
            | "we"
            | "were"
            | "what"
            | "when"
            | "where"
            | "which"
            | "while"
            | "who"
            | "whom"
            | "why"
            | "will"
            | "with"
            | "would"
            | "you"
            | "your"
    )
}

/// Lightweight Porter-inspired English suffix stemmer (pure Rust, ASCII-safe).
/// Reduces common inflections without aggressively mangling short technical terms.
pub fn stem_word(word: &str) -> String {
    if !word.is_ascii() || word.len() <= 3 {
        return word.to_string();
    }
    let mut s = word.to_string();

    // Step 1: Plurals
    if s.ends_with("sses") || s.ends_with("ies") && s.len() > 4 {
        let trim = if s.ends_with("sses") { 2 } else { 3 };
        let new_len = s.len() - trim;
        s.truncate(new_len);
        if trim == 3 {
            s.push('y');
        }
    } else if s.ends_with('s') && !s.ends_with("ss") && !s.ends_with("us") && !s.ends_with("is") {
        s.pop();
    }

    // Step 2: Verb/participle endings
    if s.len() > 6 && s.ends_with("ations") {
        let n = s.len() - 6;
        s.truncate(n);
        s.push('e');
    } else if s.len() > 5 && s.ends_with("ation") {
        let n = s.len() - 5;
        s.truncate(n);
        s.push('e');
    } else if s.len() > 5 && s.ends_with("ing") && has_vowel(&s[..s.len() - 3]) {
        let n = s.len() - 3;
        s.truncate(n);
        dedupe_trailing_consonant(&mut s);
    } else if s.len() > 4 && s.ends_with("ed") && has_vowel(&s[..s.len() - 2]) {
        let n = s.len() - 2;
        s.truncate(n);
        dedupe_trailing_consonant(&mut s);
    }

    // Step 3: Common derivational suffixes
    for (suffix, replacement) in [
        ("iveness", "ive"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("ization", "ize"),
        ("isation", "ize"),
        ("ational", "ate"),
        ("biliti", "ble"),
        ("ments", ""),
        ("ment", ""),
        ("ness", ""),
        ("able", ""),
        ("ible", ""),
        ("ator", "ate"),
        ("ies", "y"),
        ("ily", "y"),
        ("ly", ""),
        ("er", ""),
    ] {
        if s.len() > suffix.len() + 3 && s.ends_with(suffix) {
            let n = s.len() - suffix.len();
            s.truncate(n);
            s.push_str(replacement);
            break;
        }
    }

    // Normalize trailing 'y' after consonant for longer words (e.g., "happy" -> "happi")
    if s.len() > 4 && s.ends_with('y') {
        let bytes = s.as_bytes();
        if !is_vowel(bytes[bytes.len() - 2]) {
            s.pop();
            s.push('i');
        }
    }

    s
}

fn is_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

fn has_vowel(s: &str) -> bool {
    s.bytes().any(is_vowel)
}

fn dedupe_trailing_consonant(s: &mut String) {
    let b = s.as_bytes();
    if b.len() >= 2 {
        let last = b[b.len() - 1];
        let prev = b[b.len() - 2];
        if last == prev && !is_vowel(last) && !matches!(last, b'l' | b's' | b'z') {
            s.pop();
        }
    }
}

/// 64-bit FNV-1a hash used for deterministic content and URL fingerprinting.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// 64-bit SimHash over token stems for near-duplicate web page detection.
pub fn simhash64(text: &str) -> u64 {
    let mut weights = [0i32; 64];
    let tokens = tokenize(text);
    if tokens.is_empty() {
        return 0;
    }
    for tok in tokens {
        let h = fnv1a_64(tok.stem.as_bytes());
        for (bit, slot) in weights.iter_mut().enumerate() {
            if (h >> bit) & 1 == 1 {
                *slot += 1;
            } else {
                *slot -= 1;
            }
        }
    }
    let mut fingerprint = 0u64;
    for (bit, &w) in weights.iter().enumerate() {
        if w > 0 {
            fingerprint |= 1u64 << bit;
        }
    }
    fingerprint
}

/// Hamming distance between two 64-bit SimHash fingerprints.
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Levenshtein edit distance between two strings (fast ASCII byte path + Unicode char fallback).
pub fn levenshtein(a: &str, b: &str) -> usize {
    if a == b {
        return 0;
    }
    if a.is_ascii() && b.is_ascii() {
        let ab = a.as_bytes();
        let bb = b.as_bytes();
        if ab.is_empty() {
            return bb.len();
        }
        if bb.is_empty() {
            return ab.len();
        }
        let mut prev: Vec<usize> = (0..=bb.len()).collect();
        let mut curr = vec![0usize; bb.len() + 1];
        for (i, &ca) in ab.iter().enumerate() {
            curr[0] = i + 1;
            for (j, &cb) in bb.iter().enumerate() {
                let cost = usize::from(ca != cb);
                curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        return prev[bb.len()];
    }
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    if a_chars.is_empty() {
        return b_chars.len();
    }
    if b_chars.is_empty() {
        return a_chars.len();
    }
    let mut prev: Vec<usize> = (0..=b_chars.len()).collect();
    let mut curr = vec![0usize; b_chars.len() + 1];

    for (i, &ca) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b_chars.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1)
                .min(curr[j] + 1)
                .min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b_chars.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_and_stem_basics() {
        let toks = tokenize("Running the fastest Rust-based search engines!");
        let stems: Vec<&str> = toks.iter().map(|t| t.stem.as_str()).collect();
        assert!(stems.contains(&"run"));
        assert!(stems.contains(&"rust"));
        assert!(stems.contains(&"search"));
        assert!(stems.contains(&"engine"));
        assert!(!stems.contains(&"the"));
    }

    #[test]
    fn query_signature_is_order_independent() {
        assert_eq!(
            query_signature("how to learn rust"),
            query_signature("rust learning")
        );
    }

    #[test]
    fn simhash_detects_near_duplicates() {
        let a = "Rust programming language provides memory safety without garbage collection";
        let b = "Rust programming language offers memory safety without garbage collection";
        let c = "Sourdough bread baking uses wild yeast flour water and salt";
        assert!(hamming_distance(simhash64(a), simhash64(b)) <= 12);
        assert!(hamming_distance(simhash64(a), simhash64(c)) > 16);
    }

    #[test]
    fn levenshtein_distance() {
        assert_eq!(levenshtein("kitten", "sitting"), 3);
        assert_eq!(levenshtein("rust", "rsut"), 2);
        assert_eq!(levenshtein("cairn", "cairn"), 0);
    }
}
