//! 极简 JSON 解析（无外部依赖）：供热词文件（hotwords.rs）与配置文件（config.rs）共用。

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    /// 对象的键值（重复键取最后一个）。
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(kv) => kv.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Json::Null => "null",
            Json::Bool(_) => "布尔",
            Json::Num(_) => "数字",
            Json::Str(_) => "字符串",
            Json::Arr(_) => "数组",
            Json::Obj(_) => "对象",
        }
    }
}

struct P<'a> {
    b: &'a [u8],
    i: usize,
}

impl P<'_> {
    fn ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.b.get(self.i).copied()
    }

    fn eat(&mut self, c: u8) -> Result<(), String> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("第 {} 字节处期望 '{}'", self.i, c as char))
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let h = self.b.get(self.i..self.i + 4).ok_or("\\u 少了 4 位")?;
        let v = u32::from_str_radix(std::str::from_utf8(h).map_err(|_| "\\u 坏了")?, 16).map_err(|_| "\\u 坏了")?;
        self.i += 4;
        Ok(v)
    }

    fn string(&mut self) -> Result<String, String> {
        self.eat(b'"')?;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let c = *self.b.get(self.i).ok_or("字符串没结束")?;
            self.i += 1;
            match c {
                b'"' => return String::from_utf8(out).map_err(|_| "字符串不是 UTF-8".to_string()),
                b'\\' => {
                    let e = *self.b.get(self.i).ok_or("转义没结束")?;
                    self.i += 1;
                    match e {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let mut ch = self.hex4()?;
                            if (0xd800..0xdc00).contains(&ch) {
                                if self.b.get(self.i) != Some(&b'\\') || self.b.get(self.i + 1) != Some(&b'u') {
                                    return Err("\\u 高位代理缺少低位".to_string());
                                }
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xdc00..0xe000).contains(&lo) {
                                    return Err("\\u 低位代理无效".to_string());
                                }
                                ch = 0x10000 + ((ch - 0xd800) << 10) + (lo - 0xdc00);
                            }
                            let ch = char::from_u32(ch).ok_or("\\u 不是合法字符")?;
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return Err(format!("不认识的转义 \\{}", e as char)),
                    }
                }
                c if c < 0x20 => return Err(format!("第 {} 字节字符串里有控制字符", self.i - 1)),
                _ => out.push(c),
            }
        }
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.i;
        if self.b.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        while matches!(self.b.get(self.i), Some(c) if c.is_ascii_digit()) {
            self.i += 1;
        }
        if self.b.get(self.i) == Some(&b'.') {
            self.i += 1;
            while matches!(self.b.get(self.i), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            while matches!(self.b.get(self.i), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "数字不是 UTF-8")?;
        s.parse::<f64>().map(Json::Num).map_err(|_| format!("第 {start} 字节数字无效: {s:?}"))
    }

    fn literal(&mut self, word: &str) -> Result<(), String> {
        if self.b[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(())
        } else {
            Err(format!("第 {} 字节无效字面量", self.i))
        }
    }

    fn value(&mut self) -> Result<Json, String> {
        match self.peek() {
            Some(b'{') => {
                self.i += 1;
                let mut kv = Vec::new();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Ok(Json::Obj(kv));
                }
                loop {
                    let k = self.string()?;
                    self.eat(b':')?;
                    let v = self.value()?;
                    kv.push((k, v));
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Json::Obj(kv));
                        }
                        Some(_) => return Err(format!("第 {} 字节对象少了 ','", self.i)),
                        None => return Err("对象没闭合".to_string()),
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                let mut a = Vec::new();
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(Json::Arr(a));
                }
                loop {
                    a.push(self.value()?);
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Json::Arr(a));
                        }
                        Some(_) => return Err(format!("第 {} 字节数组少了 ','", self.i)),
                        None => return Err("数组没闭合".to_string()),
                    }
                }
            }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.literal("true").map(|_| Json::Bool(true)),
            Some(b'f') => self.literal("false").map(|_| Json::Bool(false)),
            Some(b'n') => self.literal("null").map(|_| Json::Null),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
            Some(_) => Err(format!("第 {} 字节不是合法 JSON 值", self.i)),
            None => Err("提前结束".to_string()),
        }
    }
}

/// 解析整个 JSON 文本（顶层任意类型；尾随非空白视为错误）。
pub fn parse(text: &str) -> Result<Json, String> {
    let mut p = P { b: text.as_bytes(), i: 0 };
    let v = p.value()?;
    p.ws();
    if p.i != p.b.len() {
        return Err(format!("第 {} 字节有多余内容", p.i));
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalars_and_containers() {
        assert_eq!(parse(" null ").unwrap(), Json::Null);
        assert_eq!(parse("true").unwrap(), Json::Bool(true));
        assert_eq!(parse("false").unwrap(), Json::Bool(false));
        assert_eq!(parse("-12.5e2").unwrap(), Json::Num(-1250.0));
        assert_eq!(parse(r#""a\"b\n\u5343\u95ee""#).unwrap().as_str(), Some("a\"b\n千问"));
        assert_eq!(parse(r#"["x", 1, {"k": [true]}]"#).unwrap().as_arr().unwrap().len(), 3);
    }

    #[test]
    fn escapes_surrogate_pair_and_errors() {
        assert_eq!(parse(r#""\ud83d\ude00""#).unwrap().as_str(), Some("😀"));
        assert!(parse("").is_err());
        assert!(parse("{bad").is_err());
        assert!(parse(r#"{"a":1,}"#).is_err());
        assert!(parse(r#"[1 2]"#).is_err());
        assert!(parse(r#""x" y"#).is_err());
        assert!(parse(r#""\ud83d""#).is_err());
        assert!(parse(r#""\q""#).is_err());
    }

    #[test]
    fn object_get_takes_last() {
        let v = parse(r#"{"a":1,"a":2,"b":{"c":[3]}}"#).unwrap();
        assert_eq!(v.get("a"), Some(&Json::Num(2.0)));
        assert_eq!(v.get("b").and_then(|x| x.get("c")).and_then(|x| x.as_arr()).map(|a| a.len()), Some(1));
        assert!(v.get("zz").is_none());
        assert_eq!(v.get("a").unwrap().type_name(), "数字");
    }
}
