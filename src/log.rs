//! JSONL 日志：一行一个 JSON 对象；`config.rs` 的 `log` 段可设开关/级别/落盘文件。
//! `log.file` 留空 → `<可执行文件目录>/../qwen3-asr.log`（部署在 /opt/qwen3-asr/bin/ 即 /opt/qwen3-asr/qwen3-asr.log）；
//! 写 `"-"` → stderr；非空 → 该路径。未调 `init` 时默认 enabled + debug + stderr。
//! 每行固定以 `{"ts":"YYYY-MM-DD HH:MM:SS.mmm","event":"…"` 开头（ts 见 `clock::stamp`），其后是各事件的字段；
//! 自由文本行 `"event":"log"`，整条消息放在 `msg`。其它 event：`serve.request`（见 serve）/ `prof` / `tr`（见 session）。
//! 级别顺序 off < error < info < debug：设 error 只出错误，设 info 出错误 + 状态行/启动行，设 debug 出全部诊断；
//! 未调 `init` 时默认 enabled + debug + stderr（保持旧行为）。

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::{Mutex, OnceLock};

/// 日志级别（配置值是阈值：输出 `level <= 阈值` 的行）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Off,
    Error,
    Info,
    Debug,
}

impl Level {
    pub fn parse(s: &str) -> Option<Level> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" => Some(Level::Off),
            "error" => Some(Level::Error),
            "info" => Some(Level::Info),
            "debug" => Some(Level::Debug),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Level::Off => "off",
            Level::Error => "error",
            Level::Info => "info",
            Level::Debug => "debug",
        }
    }
}

/// `log` 配置段。
#[derive(Debug)]
pub struct LogConfig {
    pub enabled: bool,
    pub level: Level,
    /// 非空 = 追加写该文件；空 = 默认文件（`default_file()`）；`"-"` = stderr。
    pub file: String,
}

impl Default for LogConfig {
    fn default() -> Self {
        LogConfig { enabled: true, level: Level::Debug, file: String::new() }
    }
}

struct Sink {
    level: Level,
    file: Option<File>,
}

static SINK: OnceLock<Mutex<Sink>> = OnceLock::new();

fn sink() -> &'static Mutex<Sink> {
    SINK.get_or_init(|| Mutex::new(Sink { level: Level::Debug, file: None }))
}

/// `log.file` 留空时的默认落盘路径：`<可执行文件目录>/../qwen3-asr.log`
/// （部署布局 /opt/qwen3-asr/bin/qwen3-asr → /opt/qwen3-asr/qwen3-asr.log）；取不到可执行文件路径 → None（stderr）。
pub fn default_file() -> Option<std::path::PathBuf> {
    let exe = std::env::current_exe().ok()?;
    Some(exe.parent()?.parent()?.join("qwen3-asr.log"))
}

/// 解析配置里的落盘目标：None = stderr，Some(路径) = 追加写该文件；`file = "-"` 强制 stderr。
fn resolve_file(file: &str) -> Result<Option<std::path::PathBuf>, String> {
    let file = file.trim();
    if file == "-" {
        return Ok(None);
    }
    if !file.is_empty() {
        return Ok(Some(std::path::PathBuf::from(file)));
    }
    let Some(p) = default_file() else { return Ok(None) };
    // exe 路径存在但父目录不在了（几乎不可能）：退回 stderr 而不是报错
    if !p.parent().is_some_and(|d| d.is_dir()) {
        return Ok(None);
    }
    Ok(Some(p))
}

/// 实际落盘目标的描述（摘要用）。
pub fn target_name(cfg: &LogConfig) -> String {
    if !cfg.enabled || cfg.level == Level::Off {
        return "关闭".to_string();
    }
    match resolve_file(&cfg.file) {
        Ok(Some(p)) => p.display().to_string(),
        _ => "stderr".to_string(),
    }
}

/// 按配置初始化（进程启动时调一次）。日志文件打开失败 → 记一条 error 并退回 stderr。
pub fn init(cfg: &LogConfig) {
    let level = if cfg.enabled { cfg.level } else { Level::Off };
    let mut file = None;
    let mut err = None;
    if level != Level::Off {
        match resolve_file(&cfg.file) {
            Ok(Some(path)) => {
                if let Some(dir) = path.parent() {
                    if !dir.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(dir);
                    }
                }
                match OpenOptions::new().create(true).append(true).open(&path) {
                    Ok(f) => file = Some(f),
                    Err(e) => err = Some(format!("日志文件 {}: {e}", path.display())),
                }
            }
            Ok(None) => {}
            Err(e) => err = Some(e),
        }
    }
    *sink().lock().unwrap_or_else(|p| p.into_inner()) = Sink { level, file };
    if let Some(e) = err {
        error(&format!("{e}，退回 stderr"));
    }
}

/// 当前阈值是否允许输出这一级（省掉被过滤行的格式化开销）。
pub fn enabled(l: Level) -> bool {
    let cur = sink().lock().unwrap_or_else(|p| p.into_inner()).level;
    cur != Level::Off && l != Level::Off && l <= cur
}

fn write_line(l: Level, line: &str) {
    let mut s = sink().lock().unwrap_or_else(|p| p.into_inner());
    if s.level == Level::Off || l == Level::Off || l > s.level {
        return;
    }
    match &mut s.file {
        Some(f) => {
            let mut buf = Vec::with_capacity(line.len() + 1);
            buf.extend_from_slice(line.as_bytes());
            buf.push(b'\n');
            let _ = f.write_all(&buf);
        }
        None => eprintln!("{line}"),
    }
}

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

/// 自由文本（`event:"log"`），按指定级别输出。
pub fn log_at(l: Level, msg: &str) {
    if enabled(l) {
        write_line(l, &line(&crate::clock::stamp(), "log", &[("msg", s(msg))]));
    }
}

/// 诊断文本（debug 级）。
pub fn text(msg: &str) {
    log_at(Level::Debug, msg);
}

/// 运维信息（info 级）。
pub fn info(msg: &str) {
    log_at(Level::Info, msg);
}

/// 错误（error 级）。
pub fn error(msg: &str) {
    log_at(Level::Error, msg);
}

/// 打一行 JSON 日志（debug），ts 取当前时间。
pub fn emit(event: &str, fields: &[(&str, String)]) {
    if enabled(Level::Debug) {
        write_line(Level::Debug, &line(&crate::clock::stamp(), event, fields));
    }
}

/// 同一时刻的一批行复用同一个 ts（如一次 dump 的 prof / trace 循环）；debug 级。
pub fn emit_at(ts: &str, event: &str, fields: &[(&str, String)]) {
    if enabled(Level::Debug) {
        write_line(Level::Debug, &line(ts, event, fields));
    }
}

/// 已构造好的整行（如 `serve.request`）按其级别输出。
pub fn raw(l: Level, line: &str) {
    write_line(l, line);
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

    #[test]
    fn default_file_sits_next_to_exe_dir_and_dash_means_stderr() {
        let p = default_file().unwrap();
        assert_eq!(p.file_name().unwrap(), "qwen3-asr.log");
        let cfg = |file: &str| LogConfig { enabled: true, level: Level::Info, file: file.to_string() };
        assert_eq!(target_name(&cfg("-")), "stderr");
        assert!(target_name(&cfg("/tmp/x.log")).ends_with("/tmp/x.log"));
        assert!(target_name(&cfg("")).ends_with("qwen3-asr.log"));
        assert_eq!(target_name(&LogConfig { enabled: false, level: Level::Info, file: String::new() }), "关闭");
    }

    #[test]
    fn level_parse_and_order() {
        assert_eq!(Level::parse(" INFO "), Some(Level::Info));
        assert_eq!(Level::parse("off"), Some(Level::Off));
        assert_eq!(Level::parse("warn"), None);
        assert!(Level::Off < Level::Error && Level::Error < Level::Info && Level::Info < Level::Debug);
        assert_eq!(Level::Debug.name(), "debug");
    }
}
