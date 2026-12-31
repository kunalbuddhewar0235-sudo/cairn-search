//! Pure-Rust robots.txt parser and matcher (User-agent, Allow, Disallow, Crawl-delay).

use std::time::Duration;

#[derive(Debug, Clone)]
struct Rule {
    allow: bool,
    pattern: String,
}

/// Compiled robots.txt rules for a single user-agent on an origin.
#[derive(Debug, Clone, Default)]
pub struct RobotsPolicy {
    rules: Vec<Rule>,
    pub crawl_delay: Option<Duration>,
    pub sitemaps: Vec<String>,
}

impl RobotsPolicy {
    /// Permissive fallback policy when robots.txt is missing or unreachable.
    pub fn allow_all() -> Self {
        Self::default()
    }

    /// Parse robots.txt content for the given crawler user-agent token (case-insensitive substring).
    pub fn parse(content: &str, agent_token: &str) -> Self {
        let token = agent_token.to_ascii_lowercase();

        #[derive(Default)]
        struct Group {
            agents: Vec<String>,
            rules: Vec<Rule>,
            crawl_delay: Option<Duration>,
        }

        let mut groups: Vec<Group> = Vec::new();
        let mut sitemaps: Vec<String> = Vec::new();
        let mut current = Group::default();
        let mut saw_rule = false;

        for raw_line in content.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let Some((field_raw, value_raw)) = line.split_once(':') else {
                continue;
            };
            let field = field_raw.trim().to_ascii_lowercase();
            let value = value_raw.trim();

            match field.as_str() {
                "sitemap" => {
                    if !value.is_empty() && sitemaps.len() < 8 {
                        sitemaps.push(value.to_string());
                    }
                }
                "user-agent" => {
                    if saw_rule && !current.agents.is_empty() {
                        groups.push(current);
                        current = Group::default();
                        saw_rule = false;
                    }
                    current.agents.push(value.to_ascii_lowercase());
                }
                "disallow" => {
                    saw_rule = true;
                    if !value.is_empty() {
                        current.rules.push(Rule {
                            allow: false,
                            pattern: value.to_string(),
                        });
                    }
                }
                "allow" => {
                    saw_rule = true;
                    if !value.is_empty() {
                        current.rules.push(Rule {
                            allow: true,
                            pattern: value.to_string(),
                        });
                    }
                }
                "crawl-delay" => {
                    saw_rule = true;
                    if let Ok(secs) = value.parse::<f64>()
                        && secs.is_finite()
                        && (0.0..=30.0).contains(&secs)
                    {
                        current.crawl_delay = Some(Duration::from_secs_f64(secs));
                    }
                }
                _ => {}
            }
        }
        if !current.agents.is_empty() {
            groups.push(current);
        }

        // Prefer groups explicitly naming our crawler over wildcard '*' groups.
        let mut specific_rules = Vec::new();
        let mut specific_delay = None;
        let mut wildcard_rules = Vec::new();
        let mut wildcard_delay = None;

        for g in groups {
            let exact_match = g.agents.iter().any(|a| {
                a != "*" && (a == &token || token.contains(a.as_str()) || a.contains(&token))
            });
            let is_wildcard = g.agents.iter().any(|a| a == "*");
            if exact_match {
                specific_rules.extend(g.rules);
                if g.crawl_delay.is_some() {
                    specific_delay = g.crawl_delay;
                }
            } else if is_wildcard {
                wildcard_rules.extend(g.rules);
                if g.crawl_delay.is_some() {
                    wildcard_delay = g.crawl_delay;
                }
            }
        }

        if !specific_rules.is_empty() || specific_delay.is_some() {
            Self {
                rules: specific_rules,
                crawl_delay: specific_delay.or(wildcard_delay),
                sitemaps,
            }
        } else {
            Self {
                rules: wildcard_rules,
                crawl_delay: wildcard_delay,
                sitemaps,
            }
        }
    }

    /// Return true if `path_and_query` is allowed to be crawled under longest-match precedence.
    pub fn is_allowed(&self, path_and_query: &str) -> bool {
        let mut best: Option<(usize, bool)> = None;
        for rule in &self.rules {
            if pattern_matches(&rule.pattern, path_and_query) {
                let specificity = rule.pattern.len();
                match best {
                    None => best = Some((specificity, rule.allow)),
                    Some((best_len, best_allow)) => {
                        if specificity > best_len
                            || (specificity == best_len && rule.allow && !best_allow)
                        {
                            best = Some((specificity, rule.allow));
                        }
                    }
                }
            }
        }
        best.map(|(_, allow)| allow).unwrap_or(true)
    }
}

/// Match robots.txt pattern supporting `*` wildcards and trailing `$` anchor.
fn pattern_matches(pattern: &str, text: &str) -> bool {
    let (anchored, pat) = match pattern.strip_suffix('$') {
        Some(p) => (true, p),
        None => (false, pattern),
    };

    let parts: Vec<&str> = pat.split('*').collect();
    if parts.is_empty() {
        return true;
    }

    let mut pos = 0usize;
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if idx == 0 {
            if !text.starts_with(part) {
                return false;
            }
            pos = part.len();
        } else if idx == parts.len() - 1 && anchored {
            return text[pos..].ends_with(part);
        } else if let Some(found) = text[pos..].find(part) {
            pos += found + part.len();
        } else {
            return false;
        }
    }

    if anchored && !parts.last().is_some_and(|p| p.is_empty()) {
        // When anchored and last part was non-empty, ensure we reached the end for single-part patterns.
        if parts.len() == 1 {
            return pos == text.len();
        }
    } else if anchored && parts.len() == 1 {
        return text.is_empty();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_match_and_wildcards() {
        let txt = "
            User-agent: *
            Disallow: /private/
            Allow: /private/public/
            Disallow: /*.json$
            Crawl-delay: 0.5
        ";
        let policy = RobotsPolicy::parse(txt, "CairnBot");
        assert!(!policy.is_allowed("/private/secret"));
        assert!(policy.is_allowed("/private/public/doc.html"));
        assert!(!policy.is_allowed("/api/data.json"));
        assert!(policy.is_allowed("/api/data.json?v=1"));
        assert_eq!(policy.crawl_delay, Some(Duration::from_millis(500)));
    }

    #[test]
    fn root_anchor_and_multi_wildcard() {
        let txt = "
            User-agent: CairnBot
            Allow: /$
            Disallow: /
        ";
        let policy = RobotsPolicy::parse(txt, "CairnBot/0.1");
        assert!(policy.is_allowed("/"));
        assert!(!policy.is_allowed("/about"));
    }
}
