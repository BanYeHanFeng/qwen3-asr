//! JSONL 日志：一行一个 JSON 对象写 stderr。
//! 每行固定以 `{"ts":"YYYY-MM-DD HH:MM:SS.mmm","event":"…"` 开头（ts 见 `clock::stamp`），其后是各事件的字段；
//! 自由文本行 `"event":"log"`，整条消息放在 `msg`。其它 event：`serve.request`（见 serve）/ `prof` / `tr`（见 session）。

/// 字符串内容的 JSON 转义（不含引号）。
pub fn esc(v: &str) -> String {
    let mut o = String::new();
    for c in v.chars() {
        match c {
            '"' => o += "\\\"",
            '\\' => o += "\\\\",
            '\n' => o += "\\n",
            '\r' => o += "\\r",
            '\t' => o += "\\t",
            c if (c as u32) < 0x20 => o += &format!("\\u{:04x}", c as u32),
            c => o.push(c),
        }
    }
    o
}

/// JSON 字符串字面量（带引号）。
pub fn s(v: &str) -> String {
    format!("\"{}\"", esc(v))
}

/// 数字字面量（原样写出）。
pub fn num(v: impl std::fmt::Display) -> String {
    v.to_string()
}

/// 一位小数的数值字面量（非有限值 → null）。
pub fn f1(v: f64) -> String {
    if v.is_finite() { format!("{v:.1}") } else { "null".to_string() }
}

/// 整行（不含换行）：`ts` + `event` + 其余字段按给定顺序。
pub fn line(ts: &str, event: &str, fields: &[(&str, String)]) -> String {
    let mut o = format!("{{\"ts\":{},\"event\":{}", s(ts), s(event));
    for (k, v) in fields {
        o.push_str(&format!(",{}:{v}", s(k)));
    }
    o.push('}');
    o
}

/// 打一行 JSON 日志（stderr），ts 取当前时间。
pub fn emit(event: &str, fields: &[(&str, String)]) {
    eprintln!("{}", line(&crate::clock::stamp(), event, fields));
}

/// 同一时刻的一批行复用同一个 ts（如一次 dump 的 prof / trace 循环）。
pub fn emit_at(ts: &str, event: &str, fields: &[(&str, String)]) {
    eprintln!("{}", line(ts, event, fields));
}

/// 自由文本日志：`{"ts":…,"event":"log","msg":"…"}`。
pub fn text(msg: &str) {
    emit("log", &[("msg", s(msg))]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_is_one_json_object() {
        let l = line("2026-12-23 22:41:38.250", "demo", &[("msg", s("a\"b\nc")), ("n", num(3)), ("x", f1(1.25))]);
        assert_eq!(l, r#"{"ts":"2026-12-23 22:41:38.250","event":"demo","msg":"a\"b\nc","n":3,"x":1.2}"#);
        assert!(!l.contains('\n'));
        assert_eq!(f1(f64::NAN), "null");
    }
}
