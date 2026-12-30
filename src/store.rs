//! 训练语料落盘：原始上传文件原样保存 + `metadata.jsonl` 清单（一行一条，含 audio/text/ts/id）。
//! `dir` 留空 → `<可执行文件目录>/../audio`（部署在 /opt/qwen3-asr/bin/ 即 /opt/qwen3-asr/audio，与 qwen3-asr.log 同层）；
//! 非空相对路径按进程 cwd 解析。目录布局：`<dir>/<YYYYMMDD>/<HHMMSS-mmm>-<id>.<ext>`，清单在 `<dir>/metadata.jsonl`；
//! 清单里的 `audio` 是相对 `<dir>` 的路径。写失败只返回 Err（调用方记 error），不影响转写响应。

use crate::config::AudioStoreConfig;
use crate::log;
use std::io::Write;
use std::path::{Path, PathBuf};

pub struct Store {
    dir: Option<PathBuf>,
}

/// `audio_store.dir` 留空时的默认目录：`<可执行文件目录>/../audio`；取不到可执行文件路径 → None（退回 cwd 的 audio）。
pub fn default_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    Some(exe.parent()?.parent()?.join("audio"))
}

impl Store {
    pub fn new(cfg: &AudioStoreConfig) -> Store {
        let raw = cfg.dir.trim();
        let dir = if !cfg.enabled {
            None
        } else if raw.is_empty() {
            Some(default_dir().unwrap_or_else(|| PathBuf::from("audio")))
        } else {
            Some(PathBuf::from(raw))
        };
        Store { dir }
    }

    pub fn enabled(&self) -> bool {
        self.dir.is_some()
    }

    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// 启动时建目录（失败返回 Err，调用方只记 error，服务照常起）。
    pub fn prepare(&self) -> Result<(), String> {
        let Some(d) = &self.dir else { return Ok(()) };
        std::fs::create_dir_all(d).map_err(|e| format!("建语音目录 {}: {e}", d.display()))
    }

    /// 存一条转写成功的数据：原始字节写 `<dir>/<天>/<时分秒-mmm>-<id>.<ext>`，再追加一行清单。
    /// `extra` 是附带清单字段（text/ctx/耗时等，按给定顺序排在基础字段之后）。
    pub fn save(&self, id: u64, ext: &str, filename: Option<&str>, bytes: &[u8], extra: &[(&str, String)]) -> Result<(), String> {
        let Some(dir) = &self.dir else { return Ok(()) };
        let ts = crate::clock::stamp();
        let (day, time) = path_parts(&ts).ok_or_else(|| format!("时间戳格式异常: {ts}"))?;
        let rel = format!("{day}/{time}-{id}.{ext}");
        let path = dir.join(&rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("建语音目录 {}: {e}", parent.display()))?;
        }
        std::fs::write(&path, bytes).map_err(|e| format!("写音频 {}: {e}", path.display()))?;
        let mut fields: Vec<(&str, String)> = vec![
            ("id", log::num(id)),
            ("audio", log::s(&rel)),
            ("ext", log::s(ext)),
            ("bytes", log::num(bytes.len())),
        ];
        if let Some(name) = filename {
            fields.push(("filename", log::s(name)));
        }
        fields.extend(extra.iter().map(|(k, v)| (*k, v.clone())));
        let line = log::line(&ts, "audio", &fields);
        let meta = dir.join("metadata.jsonl");
        let mut buf = line.into_bytes();
        buf.push(b'\n');
        let res = std::fs::OpenOptions::new().create(true).append(true).open(&meta).and_then(|mut f| f.write_all(&buf));
        if let Err(e) = res {
            let _ = std::fs::remove_file(&path);
            return Err(format!("写清单 {}: {e}", meta.display()));
        }
        Ok(())
    }
}

/// `YYYY-MM-DD HH:MM:SS.mmm` → ("YYYYMMDD", "HHMMSS-mmm")。
fn path_parts(ts: &str) -> Option<(String, String)> {
    let b = ts.as_bytes();
    if b.len() != 23 || b[4] != b'-' || b[7] != b'-' || b[10] != b' ' || b[13] != b':' || b[16] != b':' || b[19] != b'.' {
        return None;
    }
    let day: String = ts[..10].chars().filter(|c| c.is_ascii_digit()).collect();
    let hms: String = ts[11..19].chars().filter(|c| c.is_ascii_digit()).collect();
    let ms = &ts[20..23];
    if day.len() != 8 || hms.len() != 6 || !ms.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some((day, format!("{hms}-{ms}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamp_becomes_path_parts() {
        assert_eq!(path_parts("2026-12-29 19:41:38.250"), Some(("20261229".into(), "194138-250".into())));
        assert!(path_parts("2026-12-29T19:41:38").is_none());
        assert!(path_parts("bad").is_none());
    }

    #[test]
    fn save_writes_original_audio_and_manifest_line() {
        let dir = std::env::temp_dir().join(format!(
            "qwen3asr-store-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        let st = Store::new(&AudioStoreConfig { enabled: true, dir: dir.to_string_lossy().into_owned() });
        assert!(st.enabled());
        st.prepare().unwrap();
        st.save(7, "wav", Some("a.WAV"), b"RIFFxxxx", &[("text", log::s("你好\n"))]).unwrap();
        let meta = std::fs::read_to_string(dir.join("metadata.jsonl")).unwrap();
        assert!(meta.ends_with('\n') && meta.matches('\n').count() == 1);
        let v = crate::json::parse(meta.trim()).unwrap();
        assert_eq!(v.get("event").and_then(|x| x.as_str()), Some("audio"));
        assert_eq!(v.get("id").and_then(|x| x.as_str()), None);
        assert_eq!(v.get("filename").and_then(|x| x.as_str()), Some("a.WAV"));
        assert_eq!(v.get("text").and_then(|x| x.as_str()), Some("你好\n"));
        let rel = v.get("audio").and_then(|x| x.as_str()).unwrap();
        assert!(rel.ends_with("-7.wav"), "{rel}");
        assert_eq!(std::fs::read(dir.join(rel)).unwrap(), b"RIFFxxxx");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_dir_defaults_to_exe_parent_audio() {
        let d = default_dir().unwrap();
        assert_eq!(d.file_name().unwrap(), "audio");
        assert!(d.parent().unwrap().is_dir());
        let st = Store::new(&AudioStoreConfig { enabled: true, dir: String::new() });
        assert_eq!(st.dir(), Some(d.as_path()));
        let st2 = Store::new(&AudioStoreConfig { enabled: true, dir: " rel/audio ".into() });
        assert_eq!(st2.dir(), Some(Path::new("rel/audio")));
    }

    #[test]
    fn disabled_store_is_noop() {
        let st = Store::new(&AudioStoreConfig { enabled: false, dir: "/nonexistent/qwen3asr-audio".into() });
        assert!(!st.enabled());
        st.prepare().unwrap();
        st.save(1, "wav", None, b"x", &[]).unwrap();
    }
}
