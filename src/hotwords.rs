//! 热词（官方 context）的 JSON 存储：`{"words": ["词1", "词2"], "context": "整段文本"}`。
//! 文件每请求重读（改文件即生效，不重启）。解析失败只报错不 panic：用空 context，服务照常。
//! 组合口径：`context` 非空 → 原样（trim）；否则 `words` 用空格拼（跟官方示例 `交易 停滞` 一致）。

use crate::json::{self, Json};

fn string_list(a: &[Json]) -> Result<Vec<String>, String> {
    a.iter()
        .map(|x| x.as_str().map(|s| s.to_string()).ok_or_else(|| format!("words 数组里有非字符串（{}）", x.type_name())))
        .collect()
}

/// 解析热词 JSON：`{"words": [...], "context": "..."}`（顶层直接写数组也行；其它键忽略）。
pub fn context_from_json(txt: &str) -> Result<String, String> {
    let v = json::parse(txt)?;
    let (words, context) = match &v {
        Json::Arr(a) => (string_list(a)?, None),
        Json::Obj(_) => {
            let words = match v.get("words") {
                None => Vec::new(),
                Some(Json::Arr(a)) => string_list(a)?,
                Some(other) => return Err(format!("\"words\" 要是字符串数组，实际是 {}", other.type_name())),
            };
            let context = match v.get("context") {
                None => None,
                Some(Json::Str(s)) => Some(s.clone()),
                Some(other) => return Err(format!("\"context\" 要是字符串，实际是 {}", other.type_name())),
            };
            (words, context)
        }
        other => return Err(format!("顶层要是对象或数组，实际是 {}", other.type_name())),
    };
    if let Some(c) = context {
        if !c.trim().is_empty() {
            return Ok(c.trim().to_string());
        }
    }
    let ws: Vec<&str> = words.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    Ok(ws.join(" "))
}

/// 读热词文件 → context。文件不存在 = 无热词（静默）；读/解析错误写日志并当无热词。
pub fn context_from_file(path: &str) -> String {
    match std::fs::read_to_string(path) {
        Ok(txt) => match context_from_json(&txt) {
            Ok(c) => c,
            Err(e) => {
                crate::eerr!("serve: 热词文件 {path}: {e}");
                String::new()
            }
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => {
            crate::eerr!("serve: 读热词文件 {path}: {e}");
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
        assert!(context_from_json(r#"{"words":[1]}"#).is_err());
        assert!(context_from_json(r#"{"context":1}"#).is_err());
        assert!(context_from_json("42").is_err());
    }
}
