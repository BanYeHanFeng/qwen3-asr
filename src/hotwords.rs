//! 热词（官方 context）的 JSON 存储：`{"words": ["词1", "词2"], "context": "整段文本"}`。
//! 文件每请求重读（改文件即生效，不重启）。解析失败只报错不 panic：用空 context，服务照常。
//! 组合口径：`context` 非空 → 原样（trim）；否则 `words` 用空格拼（跟官方示例 `交易 停滞` 一致）。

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
                            let h = self.b.get(self.i..self.i + 4).ok_or("\\u 少了 4 位")?;
                            let v = u32::from_str_radix(std::str::from_utf8(h).map_err(|_| "\\u 坏了")?, 16).map_err(|_| "\\u 坏了")?;
                            self.i += 4;
                            let ch = char::from_u32(v).ok_or("\\u 是代理对（不支持）")?;
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return Err(format!("不认识的转义 \\{}", e as char)),
                    }
                }
                _ => out.push(c),
            }
        }
    }

    /// 跳过不认识的键的值（字符串 / 数组 / 对象 / 标量）。
    fn skip_value(&mut self) -> Result<(), String> {
        match self.peek() {
            Some(b'"') => self.string().map(|_| ()),
            Some(b'[') | Some(b'{') => {
                let (open, close) = if self.peek() == Some(b'[') { (b'[', b']') } else { (b'{', b'}') };
                let mut depth = 0usize;
                loop {
                    let c = self.peek().ok_or("括号没闭合")?;
                    if c == b'"' {
                        self.string()?;
                        continue;
                    }
                    self.i += 1;
                    if c == open {
                        depth += 1;
                    } else if c == close {
                        depth -= 1;
                        if depth == 0 {
                            return Ok(());
                        }
                    }
                }
            }
            Some(_) => {
                while let Some(c) = self.peek() {
                    if c == b',' || c == b'}' || c == b']' {
                        break;
                    }
                    self.i += 1;
                }
                Ok(())
            }
            None => Err("提前结束".to_string()),
        }
    }

    fn string_array(&mut self) -> Result<Vec<String>, String> {
        self.eat(b'[')?;
        let mut v = Vec::new();
        loop {
            if self.peek() == Some(b']') {
                self.i += 1;
                return Ok(v);
            }
            v.push(self.string()?);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(v);
                }
                _ => return Err("数组少了 ','".to_string()),
            }
        }
    }
}

/// 解析热词 JSON：`{"words": [...], "context": "..."}`（顶层直接写数组也行；其它键忽略）。
pub fn context_from_json(txt: &str) -> Result<String, String> {
    let mut p = P { b: txt.as_bytes(), i: 0 };
    let mut words: Vec<String> = Vec::new();
    let mut context: Option<String> = None;
    match p.peek() {
        Some(b'[') => words = p.string_array()?,
        Some(b'{') => {
            p.eat(b'{')?;
            loop {
                if p.peek() == Some(b'}') {
                    break;
                }
                let k = p.string()?;
                p.eat(b':')?;
                match k.as_str() {
                    "words" => words = p.string_array()?,
                    "context" => context = Some(p.string()?),
                    _ => p.skip_value()?,
                }
                match p.peek() {
                    Some(b',') => p.i += 1,
                    Some(b'}') => break,
                    _ => return Err("对象格式不对".to_string()),
                }
            }
        }
        _ => return Err("顶层要是对象或数组".to_string()),
    }
    if let Some(c) = context {
        if !c.trim().is_empty() {
            return Ok(c.trim().to_string());
        }
    }
    let ws: Vec<&str> = words.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    Ok(ws.join(" "))
}

/// 读热词文件 → context。文件不存在 = 无热词（静默）；读/解析错误写 stderr 并当无热词。
pub fn context_from_file(path: &str) -> String {
    match std::fs::read_to_string(path) {
        Ok(txt) => match context_from_json(&txt) {
            Ok(c) => c,
            Err(e) => {
                crate::elog!("serve: 热词文件 {path}: {e}");
                String::new()
            }
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => {
            crate::elog!("serve: 读热词文件 {path}: {e}");
            String::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_join_with_space() {
        assert_eq!(context_from_json(r#"{"words": ["千问", "达摩院"]}"#).unwrap(), "千问 达摩院");
        assert_eq!(context_from_json(r#"["a","b"]"#).unwrap(), "a b");
        assert_eq!(context_from_json(r#"{"words": []}"#).unwrap(), "");
        assert_eq!(context_from_json("{  }").unwrap(), "");
    }

    #[test]
    fn context_wins_and_escapes() {
        assert_eq!(context_from_json(r#"{"words":["a"],"context":" 热词：\"千问\"\n"}"#).unwrap(), "热词：\"千问\"");
        assert_eq!(context_from_json(r#"{"context":"","words":["a","b"]}"#).unwrap(), "a b");
        assert_eq!(context_from_json(r#"{"words":["a"],"meta":{"x":[1,2]},"n":3}"#).unwrap(), "a");
        assert_eq!(context_from_json(r#"{"context":"\u5343\u95ee"}"#).unwrap(), "千问");
        assert!(context_from_json("{bad").is_err());
        assert!(context_from_json("").is_err());
    }
}
