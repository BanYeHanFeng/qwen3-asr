//! HTTP 服务 —— `POST /v1/audio/transcriptions`（multipart 的 `file` 字段）→ `{"text": "..."}`。
//! `GET /health` → `{"status":"ok"}`。单请求串行：一个 TcpListener，逐连接读请求 → 处理 → 回包 → 关连接。
//! 热词走官方 context 机制（system turn）—— `--hotwords <文本>` 或 `--hotwords-file <热词.json>`，
//! 文件每请求重读（改文件即生效，不重启）。客户端不传字段，热词全在服务端定。

use crate::audio;
use crate::hotwords;
use crate::log;
use crate::run::{self, Asr};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

pub struct ServeOpts {
    pub host: String,
    pub port: u16,
    pub max_tokens: usize,
    /// 固定热词/背景文本（整段原样作为 context）。
    pub hotwords: Option<String>,
    /// 热词 JSON 文件（`{"words":[...],"context":"..."}`）：每请求重读。
    pub hotwords_file: Option<String>,
    /// 训练语音落盘（配置 `audio_store`）。
    pub store: crate::store::Store,
}

/// 当前请求的 context 文本：文件优先（改文件即生效），否则用 `--hotwords`。
fn context_text(opts: &ServeOpts) -> String {
    if let Some(p) = &opts.hotwords_file {
        return hotwords::context_from_file(p);
    }
    opts.hotwords.as_deref().unwrap_or("").trim().to_string()
}

pub fn serve(llm: &str, mmproj: &str, opts: &ServeOpts) {
    let mut asr = Asr::new(llm, mmproj);
    match opts.store.prepare() {
        Ok(()) => match opts.store.dir() {
            Some(d) => crate::einfo!("audio_store: 开启，目录 {}", d.display()),
            None => crate::einfo!("audio_store: 关闭"),
        },
        Err(e) => crate::eerr!("audio_store: {e}（转写照常，存盘会失败）"),
    }
    let listener = TcpListener::bind((opts.host.as_str(), opts.port))
        .unwrap_or_else(|e| panic!("bind {}:{}: {e}", opts.host, opts.port));
    let hw = match (&opts.hotwords_file, &opts.hotwords) {
        (Some(p), _) => format!("热词 JSON {p}（每请求重读）"),
        (None, Some(t)) => format!("热词 {t:?}"),
        (None, None) => "无热词".to_string(),
    };
    crate::einfo!(
        "serve: 模型已加载，http://{}:{}/v1/audio/transcriptions（max-tokens {}，{hw}，单请求串行）",
        opts.host,
        opts.port,
        opts.max_tokens
    );
    let mut seq = 0u64;
    for conn in listener.incoming() {
        match conn {
            Ok(s) => handle(s, opts, &mut asr, &mut seq),
            Err(e) => crate::eerr!("serve: accept: {e}"),
        }
    }
}

/// 每请求状态行（JSONL，一行一个对象，写 stderr）：`/health` 不打。
/// 公共字段 `ts` 本地时间戳、`event` 固定 "serve.request"、`method`/`path`（读请求失败为 null）、
/// `status`、`ms` 总耗时（含读请求体与回包）、`read_ms`/`resp_ms`；业务字段见 `Note`。
fn handle(mut s: TcpStream, opts: &ServeOpts, asr: &mut Asr, seq: &mut u64) {
    let _ = s.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(60)));
    let t0 = Instant::now();
    let mut read_ms = 0.0;
    let (method, path, status, body, note) = match read_request(&mut s) {
        Err(e) => (None, None, 400, json_error(&e), Note::Fail(e)),
        Ok(req) => {
            read_ms = t0.elapsed().as_secs_f64() * 1e3;
            let (status, body, note) = match (req.method.as_str(), req.path.as_str()) {
                ("GET", "/health") => (200, r#"{"status":"ok"}"#.to_string(), Note::Silent),
                ("POST", "/v1/audio/transcriptions") => transcribe(&req, opts, asr, seq),
                (m, p) => {
                    let e = format!("no route {m} {p}");
                    (404, json_error(&e), Note::Fail(e))
                }
            };
            (Some(req.method), Some(req.path), status, body, note)
        }
    };
    let t_resp = Instant::now();
    let r = respond(&mut s, status, &body);
    let resp_ms = t_resp.elapsed().as_secs_f64() * 1e3;
    if let Err(e) = r {
        crate::eerr!("serve: respond: {e}");
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    if let Some(line) = note.json(method.as_deref(), path.as_deref(), status, ms, read_ms, resp_ms) {
        log::raw(note.level(), &line);
    }
}

/// 状态行的业务字段。
enum Note {
    /// 不打状态行（`/health`）。
    Silent,
    /// 400/404/500：只带 `error`。
    Fail(String),
    /// 音频被判跳过：`id`/`bytes`/`skip`。
    Skip { id: u64, bytes: usize, why: String },
    /// 转写成功：`id`/`bytes`/`text`/`ctx` 与分段耗时。
    Done { id: u64, bytes: usize, text: String, ctx: usize, write_ms: f64, prep_ms: f64, tr_ms: f64 },
}

impl Note {
    /// 状态行级别：失败 error，其余 info（`/health` 不打）。
    fn level(&self) -> log::Level {
        match self {
            Note::Silent | Note::Skip { .. } | Note::Done { .. } => log::Level::Info,
            Note::Fail(_) => log::Level::Error,
        }
    }

    /// 一行 JSONL（`serve.request`）；`Silent` → None。
    fn json(&self, method: Option<&str>, path: Option<&str>, status: u16, ms: f64, read_ms: f64, resp_ms: f64) -> Option<String> {
        if matches!(self, Note::Silent) {
            return None;
        }
        let opt = |v: Option<&str>| v.map_or_else(|| "null".to_string(), log::s);
        let mut f: Vec<(&str, String)> = vec![
            ("method", opt(method)),
            ("path", opt(path)),
            ("status", log::num(status)),
            ("ms", log::f1(ms)),
            ("read_ms", log::f1(read_ms)),
            ("resp_ms", log::f1(resp_ms)),
        ];
        match self {
            Note::Silent => {}
            Note::Fail(e) => f.push(("error", log::s(e))),
            Note::Skip { id, bytes, why } => {
                f.push(("id", log::num(id)));
                f.push(("bytes", log::num(bytes)));
                f.push(("skip", log::s(why)));
            }
            Note::Done { id, bytes, text, ctx, write_ms, prep_ms, tr_ms } => {
                f.push(("id", log::num(id)));
                f.push(("bytes", log::num(bytes)));
                f.push(("text", log::s(text)));
                f.push(("ctx", log::num(ctx)));
                f.push(("write_ms", log::f1(*write_ms)));
                f.push(("prep_ms", log::f1(*prep_ms)));
                f.push(("transcribe_ms", log::f1(*tr_ms)));
            }
        }
        Some(log::line(&crate::clock::stamp(), "serve.request", &f))
    }
}

/// 转写：返回 (状态码, 响应体, 状态行业务字段)。
fn transcribe(req: &Request, opts: &ServeOpts, asr: &mut Asr, seq: &mut u64) -> (u16, String, Note) {
    let ct = req.headers.get("content-type").cloned().unwrap_or_default();
    let Some((ext, bytes, filename)) = multipart_file(&ct, &req.body) else {
        let e = "multipart/form-data 里没有 file 字段";
        return (400, json_error(e), Note::Fail(e.to_string()));
    };
    *seq += 1;
    let id = *seq;
    let t0 = Instant::now();
    let tmp = format!("{}/qwen3asr-srv-{}-{}.{ext}", std::env::temp_dir().display(), std::process::id(), id);
    if let Err(e) = std::fs::write(&tmp, &bytes) {
        let e = format!("write {tmp}: {e}");
        return (500, json_error(&e), Note::Fail(e));
    }
    let t_write = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let prep = audio::prepare(&tmp);
    let _ = std::fs::remove_file(&tmp);
    let t_prep = t1.elapsed().as_secs_f64() * 1e3;
    if let Some(why) = &prep.skip {
        return (200, json_text(""), Note::Skip { id, bytes: bytes.len(), why: why.clone() });
    }
    let ctx = context_text(opts);
    let mut texts: Vec<String> = Vec::new();
    let t2 = Instant::now();
    for chunk in &prep.chunks {
        let (_ids, raw) = asr.transcribe(chunk, opts.max_tokens, &ctx);
        texts.push(run::body(&raw));
    }
    let t_tr = t2.elapsed().as_secs_f64() * 1e3;
    let text = run::join_texts(&texts);
    let n_ctx = ctx.chars().count();
    if opts.store.enabled() && !text.trim().is_empty() {
        let extra: Vec<(&str, String)> = vec![
            ("text", log::s(&text)),
            ("ctx", log::num(n_ctx)),
            ("write_ms", log::f1(t_write)),
            ("prep_ms", log::f1(t_prep)),
            ("transcribe_ms", log::f1(t_tr)),
        ];
        if let Err(e) = opts.store.save(id, &ext, filename.as_deref(), &bytes, &extra) {
            crate::eerr!("audio_store: {e}");
        }
    }
    let body = json_text(&text);
    (200, body, Note::Done { id, bytes: bytes.len(), text, ctx: n_ctx, write_ms: t_write, prep_ms: t_prep, tr_ms: t_tr })
}

struct Request {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn read_request(s: &mut TcpStream) -> Result<Request, String> {
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 16384];
    let head_end = loop {
        if let Some(p) = find(&buf, b"\r\n\r\n", 0) {
            break p;
        }
        if buf.len() > 64 * 1024 {
            return Err("request head too large".into());
        }
        let n = s.read(&mut tmp).map_err(|e| format!("read: {e}"))?;
        if n == 0 {
            return Err("eof in request head".into());
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let mut it = lines.next().unwrap_or("").split_whitespace();
    let method = it.next().unwrap_or("").to_ascii_uppercase();
    let path = it.next().unwrap_or("/").split('?').next().unwrap_or("/").to_string();
    let mut headers = HashMap::new();
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    if headers.get("expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue")) {
        s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").and_then(|_| s.flush()).map_err(|e| format!("write 100: {e}"))?;
    }
    if headers.contains_key("transfer-encoding") {
        return Err("chunked body not supported".into());
    }
    let len: usize = match headers.get("content-length") {
        Some(v) => v.parse().map_err(|_| format!("bad content-length {v}"))?,
        None => 0,
    };
    let mut body = buf[head_end + 4..].to_vec();
    body.truncate(len);
    while body.len() < len {
        let n = s.read(&mut tmp).map_err(|e| format!("read body: {e}"))?;
        if n == 0 {
            return Err("eof in request body".into());
        }
        body.extend_from_slice(&tmp[..n]);
    }
    Ok(Request { method, path, headers, body })
}

fn respond(s: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Internal Server Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes())?;
    s.write_all(body.as_bytes())?;
    s.flush()
}

fn json_text(t: &str) -> String {
    format!(r#"{{"text":{}}}"#, log::s(t))
}

fn json_error(m: &str) -> String {
    format!(r#"{{"error":{}}}"#, log::s(m))
}

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || hay.len() < from + needle.len() {
        return None;
    }
    (from..=hay.len() - needle.len()).find(|&i| &hay[i..i + needle.len()] == needle)
}

/// multipart/form-data 里 `name="file"` 那段 → (扩展名, 内容, 原始文件名)。
fn multipart_file(content_type: &str, body: &[u8]) -> Option<(String, Vec<u8>, Option<String>)> {
    if !content_type.to_ascii_lowercase().starts_with("multipart/form-data") {
        return None;
    }
    let boundary = content_type.split(';').filter_map(|p| p.trim().strip_prefix("boundary=")).next()?.trim_matches('"').to_string();
    if boundary.is_empty() {
        return None;
    }
    let delim = format!("--{boundary}").into_bytes();
    let mut pos = find(body, &delim, 0)? + delim.len();
    loop {
        if body[pos..].starts_with(b"--") {
            return None;
        }
        if body[pos..].starts_with(b"\r\n") {
            pos += 2;
        }
        let head_end = find(body, b"\r\n\r\n", pos)?;
        let raw = String::from_utf8_lossy(&body[pos..head_end]);
        let headers = raw.to_ascii_lowercase();
        let data_start = head_end + 4;
        let next = find(body, &delim, data_start)?;
        let mut data_end = next;
        if data_end >= data_start + 2 && &body[data_end - 2..data_end] == b"\r\n" {
            data_end -= 2;
        }
        if headers.contains("name=\"file\"") {
            // 文件名保留原始大小写：lower 串与原串字节等长，下标可直接回原串切
            let filename = headers
                .find("filename=\"")
                .and_then(|i| raw.get(i + 10..)?.split('"').next())
                .map(str::trim)
                .filter(|f| !f.is_empty())
                .map(|f| f.to_string());
            let ext = filename
                .as_deref()
                .and_then(|f| f.rsplit_once('.'))
                .map(|(_, e)| e.to_ascii_lowercase())
                .filter(|e| !e.is_empty() && e.chars().all(|c| c.is_ascii_alphanumeric()))
                .unwrap_or_else(|| "wav".to_string());
            return Some((ext, body[data_start..data_end].to_vec(), filename));
        }
        pos = next + delim.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multipart_takes_file_field() {
        let ct = "multipart/form-data; boundary=----qwen3asrabc";
        let body = b"------qwen3asrboundary\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nhi\r\n------qwen3asrboundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.WAV\"\r\nContent-Type: audio/wav\r\n\r\nRIFFxxxx\r\n------qwen3asrboundary--\r\n";
        let (ext, data, name) = multipart_file(&ct.replace("qwen3asrabc", "qwen3asrboundary"), body).unwrap();
        assert_eq!(ext, "wav");
        assert_eq!(data, b"RIFFxxxx");
        assert_eq!(name.as_deref(), Some("a.WAV"));
        assert!(multipart_file("application/json", body).is_none());
    }

    #[test]
    fn status_line_is_one_json_object() {
        let d = Note::Done { id: 7, bytes: 12, text: "a\"b\nc".into(), ctx: 3, write_ms: 0.1, prep_ms: 0.4, tr_ms: 162.8 };
        let s = d.json(Some("POST"), Some("/v1/audio/transcriptions"), 200, 328.4, 1.2, 0.1).unwrap();
        assert!(s.starts_with(r#"{"ts":"20"#) && s.contains(r#""event":"serve.request""#), "{s}");
        assert!(
            s.ends_with(r#""method":"POST","path":"/v1/audio/transcriptions","status":200,"ms":328.4,"read_ms":1.2,"resp_ms":0.1,"id":7,"bytes":12,"text":"a\"b\nc","ctx":3,"write_ms":0.1,"prep_ms":0.4,"transcribe_ms":162.8}"#),
            "{s}"
        );
        assert!(!s.contains('\n'));
        assert_eq!(d.level(), log::Level::Info);
        assert!(Note::Silent.json(Some("GET"), Some("/health"), 200, 0.1, 0.1, 0.0).is_none());
        let fail = Note::Fail("no route HEAD /".into());
        assert_eq!(fail.level(), log::Level::Error);
        let f = fail.json(None, None, 404, 0.4, 0.3, 0.1).unwrap();
        assert!(f.contains(r#""method":null,"path":null"#) && f.contains(r#""error":"no route HEAD /""#), "{f}");
        let k = Note::Skip { id: 3, bytes: 5, why: "静音".into() }.json(Some("POST"), Some("/v1/audio/transcriptions"), 200, 9.0, 1.0, 0.0).unwrap();
        assert!(k.ends_with(r#""id":3,"bytes":5,"skip":"静音"}"#), "{k}");
    }

    #[test]
    fn json_escapes_quotes() {
        assert_eq!(json_text("a\"b\\c\nd"), "{\"text\":\"a\\\"b\\\\c\\nd\"}");
    }
}
