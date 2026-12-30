//! 配置文件（JSON，字段都可省；未知键忽略）：日志与训练语音存储。
//! 查找顺序：`--config <path>`（显式，必须可读）→ `$QWEN3_ASR_CONFIG` → `./config.json`
//! → `<可执行文件目录>/config.json` → 都没有用默认值。读取/解析失败直接报错（绝不带着半懂配置跑）。
//! 结构：`{"log":{"enabled":true,"level":"debug","file":""},"audio_store":{"enabled":false,"dir":"audio"}}`
//! `log.file` 留空 = 默认文件 `<可执行文件目录>/../qwen3-asr.log`；`"-"` = stderr；非空 = 该路径。
//! `audio_store.dir` 留空 = 默认目录 `<可执行文件目录>/../audio`；非空相对路径按进程 cwd 解析。

use crate::json::{self, Json};
use crate::log::{Level, LogConfig};

#[derive(Debug)]
pub struct Config {
    pub log: LogConfig,
    pub audio_store: AudioStoreConfig,
}

#[derive(Debug)]
pub struct AudioStoreConfig {
    pub enabled: bool,
    /// 原始上传音频与 `metadata.jsonl` 的根目录；留空 = `<可执行文件目录>/../audio`，非空相对路径按 cwd。
    pub dir: String,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            log: LogConfig::default(),
            audio_store: AudioStoreConfig { enabled: false, dir: String::new() },
        }
    }
}

fn expect_bool(v: &Json, key: &str) -> Result<bool, String> {
    v.as_bool().ok_or_else(|| format!("{key} 要是布尔值，实际是 {}", v.type_name()))
}

fn expect_str<'a>(v: &'a Json, key: &str) -> Result<&'a str, String> {
    v.as_str().ok_or_else(|| format!("{key} 要是字符串，实际是 {}", v.type_name()))
}

/// 解析配置文本（默认值打底，只覆盖给出的字段）。
pub fn parse(txt: &str) -> Result<Config, String> {
    let root = json::parse(txt)?;
    if !matches!(root, Json::Obj(_)) {
        return Err(format!("顶层要是对象，实际是 {}", root.type_name()));
    }
    let mut cfg = Config::default();
    if let Some(log) = root.get("log") {
        if !matches!(log, Json::Obj(_)) {
            return Err(format!("log 要是对象，实际是 {}", log.type_name()));
        }
        if let Some(v) = log.get("enabled") {
            cfg.log.enabled = expect_bool(v, "log.enabled")?;
        }
        if let Some(v) = log.get("level") {
            let s = expect_str(v, "log.level")?;
            cfg.log.level = Level::parse(s).ok_or_else(|| format!("log.level 无效: {s:?}（可选 off/error/info/debug）"))?;
        }
        if let Some(v) = log.get("file") {
            cfg.log.file = expect_str(v, "log.file")?.to_string();
        }
    }
    if let Some(st) = root.get("audio_store") {
        if !matches!(st, Json::Obj(_)) {
            return Err(format!("audio_store 要是对象，实际是 {}", st.type_name()));
        }
        if let Some(v) = st.get("enabled") {
            cfg.audio_store.enabled = expect_bool(v, "audio_store.enabled")?;
        }
        if let Some(v) = st.get("dir") {
            cfg.audio_store.dir = expect_str(v, "audio_store.dir")?.to_string();
        }
    }
    Ok(cfg)
}

/// 读配置，返回 (配置, 实际读的文件路径)。没有配置文件 → 默认值 + None。
pub fn load(explicit: Option<&str>) -> Result<(Config, Option<String>), String> {
    let explicit = explicit
        .map(|s| s.to_string())
        .or_else(|| std::env::var("QWEN3_ASR_CONFIG").ok().filter(|s| !s.trim().is_empty()));
    if let Some(path) = explicit {
        let cfg = load_file(&path)?;
        return Ok((cfg, Some(path)));
    }
    let mut candidates: Vec<String> = vec!["config.json".to_string()];
    if let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())) {
        let s = dir.join("config.json").to_string_lossy().into_owned();
        if !candidates.contains(&s) {
            candidates.push(s);
        }
    }
    for path in candidates {
        if std::path::Path::new(&path).exists() {
            let cfg = load_file(&path)?;
            return Ok((cfg, Some(path)));
        }
    }
    Ok((Config::default(), None))
}

fn load_file(path: &str) -> Result<Config, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("读配置 {path}: {e}"))?;
    parse(&txt).map_err(|e| format!("配置 {path}: {e}"))
}

/// 启动时一行配置摘要（info 级）；`with_store` 为 false 时只讲日志（run 子命令不用语音存储）。
pub fn announce(cfg: &Config, path: Option<&str>, with_store: bool) {
    let src = path.unwrap_or("无配置文件（默认值）");
    let level = if cfg.log.enabled { cfg.log.level.name() } else { "off" };
    let file = crate::log::target_name(&cfg.log);
    if with_store {
        let store = if cfg.audio_store.enabled { format!("开（{}）", cfg.audio_store.dir) } else { "关".to_string() };
        crate::einfo!("config: {src} | 日志 level {level} file {file} | 语音存储 {store}");
    } else {
        crate::einfo!("config: {src} | 日志 level {level} file {file}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_keep_old_behavior() {
        let c = parse("{}").unwrap();
        assert!(c.log.enabled);
        assert_eq!(c.log.level, Level::Debug);
        assert_eq!(c.log.file, "");
        assert!(!c.audio_store.enabled);
        assert_eq!(c.audio_store.dir, "");
    }

    #[test]
    fn full_config_parses() {
        let c = parse(r#"{"log":{"enabled":false,"level":"info","file":"/var/log/a.log"},"audio_store":{"enabled":true,"dir":"/data/train"}}"#).unwrap();
        assert!(!c.log.enabled);
        assert_eq!(c.log.level, Level::Info);
        assert_eq!(c.log.file, "/var/log/a.log");
        assert!(c.audio_store.enabled);
        assert_eq!(c.audio_store.dir, "/data/train");
    }

    #[test]
    fn unknown_keys_ignored_and_bad_types_rejected() {
        let c = parse(r#"{"log":{"level":"ERROR","x":1},"extra":{"a":[1,2]}}"#).unwrap();
        assert_eq!(c.log.level, Level::Error);
        assert!(parse(r#"{"log":{"enabled":"true"}}"#).unwrap_err().contains("log.enabled"));
        assert!(parse(r#"{"log":{"level":"warn"}}"#).unwrap_err().contains("log.level"));
        assert!(parse(r#"{"audio_store":{"enabled":"yes"}}"#).unwrap_err().contains("audio_store.enabled"));
        let auto = parse(r#"{"audio_store":{"enabled":true}}"#).unwrap();
        assert!(auto.audio_store.enabled && auto.audio_store.dir.is_empty());
        assert!(parse(r#"{"log":1}"#).unwrap_err().contains("log 要是对象"));
        assert!(parse("[]").unwrap_err().contains("顶层要是对象"));
    }

    #[test]
    fn load_explicit_file_and_missing() {
        let p = std::env::temp_dir().join(format!("qwen3asr-cfg-test-{}.json", std::process::id()));
        std::fs::write(&p, r#"{"log":{"level":"error"}}"#).unwrap();
        let (c, used) = load(Some(p.to_str().unwrap())).unwrap();
        assert_eq!(c.log.level, Level::Error);
        assert_eq!(used.as_deref(), Some(p.to_str().unwrap()));
        let _ = std::fs::remove_file(&p);
        assert!(load(Some("/nonexistent/qwen3asr.json")).is_err());
    }
}
