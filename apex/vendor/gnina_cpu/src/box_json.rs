//! Minimal RFC-8259 JSON reader and docking search-box loader (`std`-only).
//!
//! Accepts both KITE/DEV `{"center_A": [x, y, z], "size_A": [sx, sy, sz]}` and
//! `{"center": [...], "size": [...]}`, optionally nested inside `"box": { ... }`,
//! as well as scalar `"center_x"/"center_y"/"center_z"` and `"size_x"/"size_y"/"size_z"`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DockingBox {
    pub center: [f64; 3],
    pub size: [f64; 3],
}

impl DockingBox {
    #[inline]
    pub fn min_corner(&self) -> [f64; 3] {
        [
            self.center[0] - 0.5 * self.size[0],
            self.center[1] - 0.5 * self.size[1],
            self.center[2] - 0.5 * self.size[2],
        ]
    }

    #[inline]
    pub fn max_corner(&self) -> [f64; 3] {
        [
            self.center[0] + 0.5 * self.size[0],
            self.center[1] + 0.5 * self.size[1],
            self.center[2] + 0.5 * self.size[2],
        ]
    }
}

pub fn load_box_json(path: &Path) -> Result<DockingBox, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read box JSON {}: {e}", path.display()))?;
    parse_box_json_str(&raw).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn parse_box_json_str(raw: &str) -> Result<DockingBox, String> {
    let text = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut parser = JsonParser::new(text);
    let root = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos < parser.bytes.len() {
        return Err("trailing characters after JSON root value".to_string());
    }

    let obj = match &root {
        JsonVal::Object(map) => match map.get("box") {
            Some(JsonVal::Object(inner)) => inner,
            _ => map,
        },
        _ => return Err("box JSON root must be a JSON object".to_string()),
    };

    let center = extract_vec3(obj, &["center_A", "center"], ("center_x", "center_y", "center_z"))
        .ok_or_else(|| "missing center_A / center in box JSON".to_string())?;
    let size = extract_vec3(obj, &["size_A", "size"], ("size_x", "size_y", "size_z"))
        .ok_or_else(|| "missing size_A / size in box JSON".to_string())?;

    for c in center {
        if !c.is_finite() {
            return Err("box center coordinates must be finite".to_string());
        }
    }
    for s in size {
        if !s.is_finite() || s <= 0.0 {
            return Err(format!("box size dimensions must be finite and > 0, got {s}"));
        }
    }

    Ok(DockingBox { center, size })
}

fn extract_vec3(
    obj: &HashMap<String, JsonVal>,
    arr_keys: &[&str],
    scalar_keys: (&str, &str, &str),
) -> Option<[f64; 3]> {
    for &k in arr_keys {
        if let Some(JsonVal::Array(items)) = obj.get(k) {
            if items.len() == 3 {
                let x = items[0].as_f64()?;
                let y = items[1].as_f64()?;
                let z = items[2].as_f64()?;
                return Some([x, y, z]);
            }
        }
    }
    let x = obj.get(scalar_keys.0)?.as_f64()?;
    let y = obj.get(scalar_keys.1)?.as_f64()?;
    let z = obj.get(scalar_keys.2)?.as_f64()?;
    Some([x, y, z])
}

#[derive(Clone, Debug)]
enum JsonVal {
    Null,
    Bool,
    Number(f64),
    Str,
    Array(Vec<JsonVal>),
    Object(HashMap<String, JsonVal>),
}

impl JsonVal {
    fn as_f64(&self) -> Option<f64> {
        match *self {
            JsonVal::Number(v) => Some(v),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "unexpected end of JSON input".to_string())?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(|_| JsonVal::Str),
            b't' => {
                self.expect_literal(b"true")?;
                Ok(JsonVal::Bool)
            }
            b'f' => {
                self.expect_literal(b"false")?;
                Ok(JsonVal::Bool)
            }
            b'n' => {
                self.expect_literal(b"null")?;
                Ok(JsonVal::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_number().map(JsonVal::Number),
            other => Err(format!(
                "unexpected JSON byte {:?} at offset {}",
                other as char, self.pos
            )),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("invalid JSON literal at offset {}", self.pos))
        }
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        let slice = &self.src[start..self.pos];
        slice
            .parse::<f64>()
            .map_err(|_| format!("invalid JSON number {slice:?}"))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err("expected '\"' starting JSON string".to_string());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| "unterminated escape in JSON string".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = self
                            .src
                            .get(self.pos..self.pos + 4)
                            .ok_or_else(|| "short \\uXXXX escape in JSON string".to_string())?;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| format!("invalid \\u{hex} escape"))?;
                        self.pos += 4;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(format!("invalid JSON escape \\{}", other as char));
                    }
                }
            } else {
                let rest = &self.src[self.pos..];
                let ch = rest
                    .chars()
                    .next()
                    .ok_or_else(|| "invalid UTF-8 in JSON string".to_string())?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_array(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Array(items));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        let mut map = HashMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' after object key at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Object(map));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dev_5avf_and_nested_box_formats() {
        let dev = r#"{
            "center_A": [23.7135, 142.764, 148.442],
            "size_A": [33.691, 39.812, 32.594],
            "source": "PDBbind pocket annotation"
        }"#;
        let b = parse_box_json_str(dev).unwrap();
        assert!((b.center[0] - 23.7135).abs() < 1e-9);
        assert!((b.size[1] - 39.812).abs() < 1e-9);

        let nested = "\u{feff}{\"box\": {\"center\": [1.0, -2.5, 3.0], \"size\": [20, 22, 24]}}";
        let b2 = parse_box_json_str(nested).unwrap();
        assert_eq!(b2.center, [1.0, -2.5, 3.0]);
        assert_eq!(b2.size, [20.0, 22.0, 24.0]);

        assert!(parse_box_json_str(r#"{"center":[0,0,0],"size":[20,0,20]}"#).is_err());
        assert!(parse_box_json_str(r#"{"center":[0,0],"size":[20,20,20]}"#).is_err());
    }
}
