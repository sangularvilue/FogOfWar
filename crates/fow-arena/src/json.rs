//! Minimal JSON value + writer (no external dependencies).

use std::fmt::Write as _;

#[derive(Clone, Debug)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Int(i64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn obj(fields: Vec<(&str, Json)>) -> Json {
        Json::Obj(fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }

    pub fn str(s: impl Into<String>) -> Json {
        Json::Str(s.into())
    }

    pub fn num(x: f64) -> Json {
        Json::Num(x)
    }

    pub fn int(x: impl Into<i64>) -> Json {
        Json::Int(x.into())
    }

    /// Pretty-prints with indentation for the first `depth` levels and
    /// compact output below (keeps per-game records on one line).
    pub fn to_string_pretty(&self, depth: usize) -> String {
        let mut s = String::new();
        self.write(&mut s, 0, depth);
        s.push('\n');
        s
    }

    fn write(&self, out: &mut String, level: usize, depth: usize) {
        let pretty = level < depth;
        let nl = |out: &mut String, l: usize| {
            if pretty {
                out.push('\n');
                for _ in 0..l {
                    out.push_str("  ");
                }
            }
        };
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Num(x) => {
                if x.is_finite() {
                    let _ = write!(out, "{x}");
                } else {
                    out.push_str("null");
                }
            }
            Json::Int(x) => {
                let _ = write!(out, "{x}");
            }
            Json::Str(s) => write_str(out, s),
            Json::Arr(v) => {
                if v.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (i, x) in v.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    nl(out, level + 1);
                    x.write(out, level + 1, depth);
                }
                nl(out, level);
                out.push(']');
            }
            Json::Obj(v) => {
                if v.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (i, (k, x)) in v.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    nl(out, level + 1);
                    write_str(out, k);
                    out.push(':');
                    if pretty {
                        out.push(' ');
                    }
                    x.write(out, level + 1, depth);
                }
                nl(out, level);
                out.push('}');
            }
        }
    }
}

fn write_str(out: &mut String, s: &str) {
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_valid_json() {
        let j = Json::obj(vec![
            ("a", Json::int(1)),
            ("b", Json::Arr(vec![Json::num(0.5), Json::Null, Json::Bool(true)])),
            ("c", Json::str("x\"y\n")),
            ("d", Json::num(f64::NAN)),
            ("e", Json::Obj(vec![])),
        ]);
        assert_eq!(
            j.to_string_pretty(0),
            "{\"a\":1,\"b\":[0.5,null,true],\"c\":\"x\\\"y\\n\",\"d\":null,\"e\":{}}\n"
        );
        assert!(j.to_string_pretty(1).starts_with("{\n  \"a\": 1,"));
    }
}
