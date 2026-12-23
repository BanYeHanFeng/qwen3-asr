//! HTTP 服务 —— `POST /v1/audio/transcriptions`（multipart 的 `file` 字段）→ `{"text": "..."}`。
//! `GET /health` → `{"status":"ok"}`。单请求串行：一个 TcpListener，逐连接读请求 → 处理 → 回包 → 关连接。
//! 热词走官方 context 机制（system turn）—— `--hotwords <文本>` 或 `--hotwords-file <热词.json>`，
//! 文件每请求重读（改文件即生效，不重启）。客户端不传字段，热词全在服务端定。

use crate::audio;
use crate::hotwords;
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
}

/// 当前请求的 context 文本：文件优先（改文件即生效），否则用 `--hotwords`。
fn context_text(opts: &ServeOpts) -> String {
    if let Some(p) = &opts.hotwords_file {
        return hotwords::context_from_file(p);
    }
    opts.hotwords.as_deref().unwrap_or("").trim().to_string()
}

pub fn serve(llm: &str, mmproj: &str, opts: &ServeOpts) {
    let listener = TcpListener::bind((opts.host.as_str(), opts.port))
        .unwrap_or_else(|e| panic!("bind {}:{}: {e}", opts.host, opts.port));
    let hw = match (&opts.hotwords_file, &opts.hotwords) {
        (Some(p), _) => format!("热词 JSON {p}（每请求重读）"),
        (None, Some(t)) => format!("热词 {t:?}"),
        (None, None) => "无热词".to_string(),
    };
    crate::elog!(
        "serve: http://{}:{}/v1/audio/transcriptions（max-tokens {}，{hw}，单请求串行）",
        opts.host,
        opts.port,
        opts.max_tokens
    );
    let mut asr: Option<Asr> = None;
    let mut seq = 0u64;
    for conn in listener.incoming() {
        match conn {
            Ok(s) => handle(s, llm, mmproj, opts, &mut asr, &mut seq),
            Err(e) => crate::elog!("serve: accept: {e}"),
        }
    }
}

/// 一个连接 = 一次请求：读请求 → 路由 → 回包 → 一行状态日志（`/health` 不打）。
/// 状态行口径：`serve: <METHOD> <PATH> → <状态码> <总耗时> ms (read X resp Y) | <业务行>`，
/// 总耗时含读请求体（客户端上传）与回包；业务行 = 转写的 bytes/文本/分段耗时或 error。
fn handle(mut s: TcpStream, llm: &str, mmproj: &str, opts: &ServeOpts, asr: &mut Option<Asr>, seq: &mut u64) {
    let _ = s.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(60)));
    let t0 = Instant::now();
    let mut read_ms = 0.0;
    let (route, status, body, note) = match read_request(&mut s) {
        Err(e) => ("-".to_string(), 400, json_error(&e), format!("error: {e}")),
        Ok(req) => {
            read_ms = t0.elapsed().as_secs_f64() * 1e3;
            let route = format!("{} {}", req.method, req.path);
            match (req.method.as_str(), req.path.as_str()) {
                ("GET", "/health") => (route, 200, r#"{"status":"ok"}"#.to_string(), String::new()),
                ("POST", "/v1/audio/transcriptions") => {
                    let (st, bd, nt) = transcribe(&req, llm, mmproj, opts, asr, seq);
                    (route, st, bd, nt)
                }
                (m, p) => {
                    let e = format!("no route {m} {p}");
                    (route, 404, json_error(&e), format!("error: {e}"))
                }
            }
        }
    };
    let t_resp = Instant::now();
    let r = respond(&mut s, status, &body);
    let resp_ms = t_resp.elapsed().as_secs_f64() * 1e3;
    if let Err(e) = r {
        crate::elog!("serve: respond: {e}");
    }
    if !note.is_empty() {
        crate::elog!(
            "serve: {route} → {status} {:.1} ms (read {read_ms:.1} resp {resp_ms:.1}) | {note}",
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
}

/// 转写：返回 (状态码, 响应体, 业务日志行)。
fn transcribe(
    req: &Request,
    llm: &str,
    mmproj: &str,
    opts: &ServeOpts,
    asr: &mut Option<Asr>,
    seq: &mut u64,
) -> (u16, String, String) {
    let ct = req.headers.get("content-type").cloned().unwrap_or_default();
    let Some((ext, bytes)) = multipart_file(&ct, &req.body) else {
        let e = "multipart/form-data 里没有 file 字段";
        return (400, json_error(e), format!("error: {e}"));
    };
    *seq += 1;
    let id = *seq;
    let t0 = Instant::now();
    let tmp = format!("{}/qwen3asr-srv-{}-{}.{ext}", std::env::temp_dir().display(), std::process::id(), id);
    if let Err(e) = std::fs::write(&tmp, &bytes) {
        let e = format!("write {tmp}: {e}");
        return (500, json_error(&e), format!("error: {e}"));
    }
    let t_write = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let prep = audio::prepare(&tmp);
    let _ = std::fs::remove_file(&tmp);
    let t_prep = t1.elapsed().as_secs_f64() * 1e3;
    if let Some(why) = &prep.skip {
        return (200, json_text(""), format!("#{id} {} B → 跳过（{why}）", bytes.len()));
    }
    let asr = asr.get_or_insert_with(|| Asr::new(llm, mmproj));
    let ctx = context_text(opts);
    let mut texts: Vec<String> = Vec::new();
    let t2 = Instant::now();
    for chunk in &prep.chunks {
        let (_ids, raw) = asr.transcribe(chunk, opts.max_tokens, &ctx);
        texts.push(run::body(&raw));
    }
    let t_tr = t2.elapsed().as_secs_f64() * 1e3;
    let text = run::join_texts(&texts);
    let note = format!(
        "#{id} {} B → {}（ctx {} 字）| write {t_write:.1} prep {t_prep:.1} transcribe {t_tr:.1} ms",
        bytes.len(),
        run::flat(&text),
        ctx.chars().count()
    );
    (200, json_text(&text), note)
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
    format!("{{\"text\":\"{}\"}}", json_escape(t))
}

fn json_error(m: &str) -> String {
    format!("{{\"error\":\"{}\"}}", json_escape(m))
}

fn json_escape(s: &str) -> String {
    let mut o = String::new();
    for c in s.chars() {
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

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || hay.len() < from + needle.len() {
        return None;
    }
    (from..=hay.len() - needle.len()).find(|&i| &hay[i..i + needle.len()] == needle)
}

/// multipart/form-data 里 `name="file"` 那段 → (扩展名, 内容)。
fn multipart_file(content_type: &str, body: &[u8]) -> Option<(String, Vec<u8>)> {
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
        let headers = String::from_utf8_lossy(&body[pos..head_end]).to_ascii_lowercase();
        let data_start = head_end + 4;
        let next = find(body, &delim, data_start)?;
        let mut data_end = next;
        if data_end >= data_start + 2 && &body[data_end - 2..data_end] == b"\r\n" {
            data_end -= 2;
        }
        if headers.contains("name=\"file\"") {
            let ext = headers
                .split("filename=\"")
                .nth(1)
                .and_then(|r| r.split('"').next())
                .and_then(|f| f.rsplit_once('.'))
                .map(|(_, e)| e.to_string())
                .filter(|e| !e.is_empty() && e.chars().all(|c| c.is_ascii_alphanumeric()))
                .unwrap_or_else(|| "wav".to_string());
            return Some((ext, body[data_start..data_end].to_vec()));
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
        let (ext, data) = multipart_file(&ct.replace("qwen3asrabc", "qwen3asrboundary"), body).unwrap();
        assert_eq!(ext, "wav");
        assert_eq!(data, b"RIFFxxxx");
        assert!(multipart_file("application/json", body).is_none());
    }

    #[test]
    fn json_escapes_quotes() {
        assert_eq!(json_text("a\"b\\c\nd"), "{\"text\":\"a\\\"b\\\\c\\nd\"}");
    }
}
