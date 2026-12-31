//! Safe pure-Rust Instant Answers: recursive-descent math calculator and physical unit converter.
//!
//! Zero `eval`, bounded recursion depth, exact floating-point guards against NaN/Inf.

/// Structured instant answer returned alongside search results when applicable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstantAnswer {
    pub kind: &'static str,
    pub expression: String,
    pub result: String,
}

/// Evaluate `query` for a math calculation or unit conversion if applicable.
pub fn compute_instant_answer(query: &str) -> Option<InstantAnswer> {
    let trimmed = query.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return None;
    }
    if let Some(unit) = try_unit_conversion(trimmed) {
        return Some(unit);
    }
    try_math_eval(trimmed)
}

fn try_math_eval(expr: &str) -> Option<InstantAnswer> {
    let cleaned = expr.trim().trim_end_matches('=').trim();
    // Require at least one arithmetic operator or math function call so bare numbers don't trigger.
    let has_op = cleaned.contains(['+', '-', '*', '/', '^'])
        || cleaned.contains("sqrt(")
        || cleaned.contains("abs(");
    if !has_op {
        return None;
    }
    let mut p = CalcParser::new(cleaned);
    let val = p.parse_expr().ok()?;
    p.skip_ws();
    if p.pos != p.bytes.len() || !val.is_finite() {
        return None;
    }
    Some(InstantAnswer {
        kind: "calculator",
        expression: cleaned.to_string(),
        result: format_clean_number(val),
    })
}

struct CalcParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> CalcParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<f64, ()> {
        let mut left = self.parse_term()?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    left += self.parse_term()?;
                }
                Some(b'-') => {
                    self.pos += 1;
                    left -= self.parse_term()?;
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_term(&mut self) -> Result<f64, ()> {
        let mut left = self.parse_power()?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    left *= self.parse_power()?;
                }
                Some(b'/') => {
                    self.pos += 1;
                    let right = self.parse_power()?;
                    if right == 0.0 {
                        return Err(());
                    }
                    left /= right;
                }
                Some(b'%') => {
                    self.pos += 1;
                    let right = self.parse_power()?;
                    if right == 0.0 {
                        return Err(());
                    }
                    left %= right;
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_power(&mut self) -> Result<f64, ()> {
        let base = self.parse_unary()?;
        self.skip_ws();
        if self.peek() == Some(b'^') {
            self.pos += 1;
            let exp = self.parse_power()?;
            if exp.abs() > 1000.0 {
                return Err(());
            }
            Ok(base.powf(exp))
        } else {
            Ok(base)
        }
    }

    fn parse_unary(&mut self) -> Result<f64, ()> {
        self.skip_ws();
        self.depth += 1;
        if self.depth > 32 {
            return Err(());
        }
        let res = match self.peek() {
            Some(b'-') => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            _ => self.parse_primary(),
        };
        self.depth -= 1;
        res
    }

    fn parse_primary(&mut self) -> Result<f64, ()> {
        self.skip_ws();
        if self.peek() == Some(b'(') {
            self.pos += 1;
            let v = self.parse_expr()?;
            self.skip_ws();
            if self.peek() != Some(b')') {
                return Err(());
            }
            self.pos += 1;
            return Ok(v);
        }

        if let Some(rest) = self.src[self.pos..].strip_prefix("sqrt(") {
            self.pos += 5;
            let _ = rest;
            let v = self.parse_expr()?;
            self.skip_ws();
            if self.peek() != Some(b')') || v < 0.0 {
                return Err(());
            }
            self.pos += 1;
            return Ok(v.sqrt());
        }

        if self.src[self.pos..].starts_with("abs(") {
            self.pos += 4;
            let v = self.parse_expr()?;
            self.skip_ws();
            if self.peek() != Some(b')') {
                return Err(());
            }
            self.pos += 1;
            return Ok(v.abs());
        }

        if self.src[self.pos..].starts_with("pi") {
            self.pos += 2;
            return Ok(std::f64::consts::PI);
        }

        let start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9' | b'.')) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(());
        }
        self.src[start..self.pos].parse::<f64>().map_err(|_| ())
    }
}

fn try_unit_conversion(query: &str) -> Option<InstantAnswer> {
    let lower = query.to_ascii_lowercase();
    let parts: Vec<&str> = lower.split_whitespace().collect();
    if parts.len() != 4 || !matches!(parts[2], "to" | "in") {
        return None;
    }
    let value: f64 = parts[0].parse().ok()?;
    if !value.is_finite() {
        return None;
    }
    let from = parts[1];
    let to = parts[3];

    let converted = match (from, to) {
        // Length
        ("km", "mi") | ("km", "miles") => Some((value * 0.621_371_192, "mi")),
        ("mi", "km") | ("miles", "km") => Some((value * 1.609_344, "km")),
        ("m", "ft") | ("meters", "feet") => Some((value * 3.280_839_895, "ft")),
        ("ft", "m") | ("feet", "meters") => Some((value * 0.3048, "m")),
        ("cm", "in") => Some((value / 2.54, "in")),
        ("in", "cm") => Some((value * 2.54, "cm")),
        // Mass
        ("kg", "lb") | ("kg", "lbs") => Some((value * 2.204_622_622, "lb")),
        ("lb", "kg") | ("lbs", "kg") => Some((value * 0.453_592_37, "kg")),
        ("g", "oz") => Some((value / 28.349_523_125, "oz")),
        ("oz", "g") => Some((value * 28.349_523_125, "g")),
        // Temperature
        ("c", "f") | ("celsius", "fahrenheit") => Some((value * 9.0 / 5.0 + 32.0, "°F")),
        ("f", "c") | ("fahrenheit", "celsius") => Some(((value - 32.0) * 5.0 / 9.0, "°C")),
        ("c", "k") => Some((value + 273.15, "K")),
        ("k", "c") => Some((value - 273.15, "°C")),
        // Data
        ("gb", "mb") => Some((value * 1024.0, "MB")),
        ("mb", "gb") => Some((value / 1024.0, "GB")),
        ("tb", "gb") => Some((value * 1024.0, "GB")),
        ("gb", "tb") => Some((value / 1024.0, "TB")),
        _ => None,
    }?;

    Some(InstantAnswer {
        kind: "conversion",
        expression: query.to_string(),
        result: format!("{} {}", format_clean_number(converted.0), converted.1),
    })
}

fn format_clean_number(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
        format!("{:.0}", v.round())
    } else {
        let s = format!("{v:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_math_and_units_safely() {
        assert_eq!(compute_instant_answer("2 + 2 * 10").unwrap().result, "22");
        assert_eq!(
            compute_instant_answer("sqrt(144) + 2^3").unwrap().result,
            "20"
        );
        assert_eq!(
            compute_instant_answer("100 c to f").unwrap().result,
            "212 °F"
        );
        assert_eq!(
            compute_instant_answer("10 km to mi").unwrap().result,
            "6.213712 mi"
        );
        assert!(compute_instant_answer("1 / 0").is_none());
        assert!(compute_instant_answer("rust search").is_none());
    }
}
