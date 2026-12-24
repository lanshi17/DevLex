//! Minimal zero-dependency JSON parser and string escaper for DevLex catalogs
//! and CLI `--json` output.

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// A parsed JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number.
    Number(f64),
    /// JSON string.
    Str(String),
    /// JSON array.
    Array(Vec<Json>),
    /// JSON object.
    Object(BTreeMap<String, Json>),
}

impl Json {
    /// Borrow as string slice if `Json::Str`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow as slice if `Json::Array`.
    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(a) => Some(a),
            _ => None,
        }
    }

    /// Borrow as map if `Json::Object`.
    pub fn as_object(&self) -> Option<&BTreeMap<String, Json>> {
        match self {
            Json::Object(m) => Some(m),
            _ => None,
        }
    }
}

/// Parse a JSON document into [`Json`].
///
/// ```
/// let val = devlex::json::parse(r#"{"term": "Vibe Coding", "tags": ["ai"]}"#).unwrap();
/// assert_eq!(val.as_object().unwrap()["term"].as_str(), Some("Vibe Coding"));
/// ```
pub fn parse(input: &str) -> Result<Json, String> {
    let mut p = Parser { src: input, pos: 0 };
    p.skip_ws();
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.src.len() {
        return Err(format!("unexpected trailing content at byte {}", p.pos));
    }
    Ok(val)
}

/// Escape a string as a quoted JSON string literal.
pub fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Format a slice of strings as a JSON array.
pub fn str_array(items: &[String]) -> String {
    let inner: Vec<String> = items.iter().map(|s| quote(s)).collect();
    format!("[{}]", inner.join(","))
}

struct Parser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn skip_ws(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_whitespace() {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> Result<Json, String> {
        self.skip_ws();
        match self.peek() {
            Some('"') => self.parse_string().map(Json::Str),
            Some('[') => self.parse_array(),
            Some('{') => self.parse_object(),
            Some('t') => self.expect_literal("true", Json::Bool(true)),
            Some('f') => self.expect_literal("false", Json::Bool(false)),
            Some('n') => self.expect_literal("null", Json::Null),
            Some(c) if c == '-' || c.is_ascii_digit() => self.parse_number(),
            Some(c) => Err(format!("unexpected character {c:?} at byte {}", self.pos)),
            None => Err("unexpected end of JSON".into()),
        }
    }

    fn expect_literal(&mut self, lit: &str, val: Json) -> Result<Json, String> {
        if self.rest().starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("expected {lit:?} at byte {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.bump() != Some('"') {
            return Err(format!("expected '\"' at byte {}", self.pos));
        }
        let mut out = String::new();
        while let Some(c) = self.bump() {
            match c {
                '"' => return Ok(out),
                '\\' => match self.bump() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('/') => out.push('/'),
                    Some('b') => out.push('\u{0008}'),
                    Some('f') => out.push('\u{000C}'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('u') => {
                        let code = self.parse_hex4()?;
                        let ch = char::from_u32(code)
                            .ok_or_else(|| format!("invalid unicode escape \\u{code:04x}"))?;
                        out.push(ch);
                    }
                    other => {
                        return Err(format!("invalid escape \\{other:?} at byte {}", self.pos));
                    }
                },
                c => out.push(c),
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let mut hex = String::with_capacity(4);
        for _ in 0..4 {
            let c = self.bump().ok_or("truncated \\u escape")?;
            hex.push(c);
        }
        u32::from_str_radix(&hex, 16).map_err(|_| format!("invalid hex escape {hex:?}"))
    }

    fn parse_number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let slice = &self.src[start..self.pos];
        slice
            .parse::<f64>()
            .map(Json::Number)
            .map_err(|_| format!("invalid number {slice:?} at byte {start}"))
    }

    fn parse_array(&mut self) -> Result<Json, String> {
        self.bump(); // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(']') {
            self.bump();
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.bump() {
                Some(',') => continue,
                Some(']') => return Ok(Json::Array(items)),
                other => return Err(format!("expected ',' or ']' in array, got {other:?}")),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Json, String> {
        self.bump(); // '{'
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some('}') {
            self.bump();
            return Ok(Json::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bump() != Some(':') {
                return Err(format!("expected ':' after key {key:?}"));
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.bump() {
                Some(',') => continue,
                Some('}') => return Ok(Json::Object(map)),
                other => return Err(format!("expected ',' or '}}' in object, got {other:?}")),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nested_utf8_and_escapes() {
        let raw = r#"{"zh": "视觉层次", "arr": [1, true, null, "a\"b\n"], "u": "\u4e2d"}"#;
        let v = parse(raw).unwrap();
        let obj = v.as_object().unwrap();
        assert_eq!(obj["zh"].as_str(), Some("视觉层次"));
        assert_eq!(obj["u"].as_str(), Some("中"));
        let arr = obj["arr"].as_array().unwrap();
        assert_eq!(arr[0], Json::Number(1.0));
        assert_eq!(arr[1], Json::Bool(true));
        assert_eq!(arr[2], Json::Null);
        assert_eq!(arr[3].as_str(), Some("a\"b\n"));
    }

    #[test]
    fn rejects_malformed_json() {
        assert!(parse("{unquoted: 1}").is_err());
        assert!(parse("[1, 2").is_err());
        assert!(parse("123 trailing").is_err());
    }

    #[test]
    fn quotes_strings_and_arrays() {
        assert_eq!(quote("hi\n\"x\""), "\"hi\\n\\\"x\\\"\"");
        assert_eq!(str_array(&["a".into(), "b".into()]), "[\"a\",\"b\"]");
    }
}
