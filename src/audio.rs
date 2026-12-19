//! 音频输入：任意格式 → 16k 单声道 f32 采样。口径同 A 的 wrapper：
//! 非 16k 单声道 s16 才 spawn ffmpeg（线性重采样够用）；<0.3 s 或峰值 < -60 dBFS → 跳过；
//! >30 s 按 silencedetect=noise=-40dB:d=0.3 的静音中点切段（无静音硬切 30 s）。

use crate::wav;

pub const MIN_DUR: f64 = 0.3;
pub const SILENCE_PEAK_DB: f64 = -60.0;
pub const MAX_CHUNK: f64 = 30.0;
const SILENCE_NOISE: &str = "-40dB";
const SILENCE_MIN: f64 = 0.3;
const SR: f64 = 16000.0;

/// 一条输入的预处理结果：`chunks` 是 ≤30 s 的片段（每段 ≤4 窗），`skip` 非空表示整条跳过。
pub struct Prepared {
    pub chunks: Vec<Vec<f32>>,
    pub skip: Option<String>,
}

fn find_bin(name: &str) -> Option<String> {
    if let Ok(p) = std::env::var(format!("QWEN3_ASR_{}", name.to_uppercase())) {
        if !p.is_empty() {
            return Some(p);
        }
    }
    let path = std::env::var("PATH").ok()?;
    path.split(':').map(|d| format!("{d}/{name}")).find(|p| std::path::Path::new(p).exists())
}

fn run(cmd: &str, args: &[&str]) -> (bool, String, String) {
    let out = std::process::Command::new(cmd).args(args).output().unwrap_or_else(|e| panic!("spawn {cmd}: {e}"));
    (out.status.success(), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// 从 ffprobe 的 JSON 里抠 "key": value（够用的极简解析）。
fn json_field<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\"");
    let rest = s[s.find(&pat)? + pat.len()..].trim_start().strip_prefix(':')?.trim_start();
    match rest.strip_prefix('"') {
        Some(r) => Some(&r[..r.find('"')?]),
        None => Some(&rest[..rest.find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-').unwrap_or(rest.len())]),
    }
}

fn probe(ffprobe: &str, path: &str) -> Option<(String, u32, u32)> {
    let (ok, out, _) = run(
        ffprobe,
        &["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name,sample_rate,channels", "-of", "json", path],
    );
    if !ok {
        return None;
    }
    Some((json_field(&out, "codec_name")?.to_string(), json_field(&out, "sample_rate")?.parse().ok()?, json_field(&out, "channels")?.parse().ok()?))
}

/// 静音中点（秒）。
fn silence_cuts(ffmpeg: &str, wav: &str) -> Vec<f64> {
    let af = format!("silencedetect=noise={SILENCE_NOISE}:d={SILENCE_MIN}");
    let (_, _, err) = run(ffmpeg, &["-v", "info", "-nostats", "-i", wav, "-af", &af, "-f", "null", "-"]);
    let nums = |tag: &str| -> Vec<f64> {
        err.lines()
            .filter_map(|l| l.split(tag).nth(1))
            .filter_map(|r| r.split_whitespace().next())
            .filter_map(|v| v.parse::<f64>().ok())
            .collect()
    };
    let (starts, ends) = (nums("silence_start:"), nums("silence_end:"));
    starts.iter().zip(ends.iter()).map(|(s, e)| (s + e) / 2.0).filter(|c| *c > 0.0).collect()
}

/// 段边界：切点取 [pos+5, pos+max] 里最靠后的静音中点（A 的 wrapper 允许漂到 1.5×max，
/// 但 B′ 的 prefill 桶上限 448 行 = 4 窗 = 30 s，所以不能超），无则硬切 max。
fn segments(dur: f64, cuts: &[f64], max_chunk: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    let mut pos = 0.0;
    while dur - pos > max_chunk {
        let cut = cuts.iter().copied().filter(|&c| c >= pos + 5.0 && c <= pos + max_chunk).fold(None, |a: Option<f64>, c| Some(a.map_or(c, |a| a.max(c))));
        let cut = cut.unwrap_or(pos + max_chunk);
        out.push((pos, cut));
        pos = cut;
    }
    out.push((pos, dur));
    out
}

/// 任意音频文件 → 预处理（片段列表 / 跳过原因）。
pub fn prepare(path: &str) -> Prepared {
    if !std::path::Path::new(path).exists() {
        return Prepared { chunks: Vec::new(), skip: Some(format!("no such file: {path}")) };
    }
    let ffmpeg = find_bin("ffmpeg");
    let mut tmp: Option<String> = None; // ffmpeg 归一出的 16k 单声道 s16 临时 wav
    let mut wav_path = path.to_string();
    // 16k 单声道 s16 wav 直读：命中就不 spawn ffprobe（每请求省 ~70 ms）
    let read = match wav::read_wav(path) {
        Ok(samples) => Ok(samples),
        Err(e) => {
            let ffprobe = find_bin("ffprobe");
            let (Some(ffmpeg_bin), Some(ffprobe_bin)) = (ffmpeg.as_deref(), ffprobe.as_deref()) else {
                return Prepared {
                    chunks: Vec::new(),
                    skip: Some(format!("{e}（非 16k 单声道 s16 wav，需要 PATH 里有 ffmpeg/ffprobe 才能转码）")),
                };
            };
            match probe(ffprobe_bin, path) {
                None => return Prepared { chunks: Vec::new(), skip: Some(format!("无法识别的音频文件: {path}")) },
                Some((codec, rate, ch)) if codec == "pcm_s16le" && rate == 16000 && ch == 1 => wav::read_wav(path),
                Some(_) => {
                    let t = format!("{}/qwen3asr-{}.wav", std::env::temp_dir().display(), std::process::id());
                    let (ok, _, err) = run(
                        ffmpeg_bin,
                        &["-v", "error", "-nostdin", "-y", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", &t],
                    );
                    if !ok {
                        return Prepared { chunks: Vec::new(), skip: Some(format!("ffmpeg 转码失败: {}", err.trim().lines().last().unwrap_or("?"))) };
                    }
                    wav_path = t.clone();
                    tmp = Some(t);
                    wav::read_wav(&wav_path)
                }
            }
        }
    };
    let res = match read {
        Err(e) => Prepared { chunks: Vec::new(), skip: Some(e) },
        Ok(samples) => {
            let dur = samples.len() as f64 / SR;
            let peak = samples.iter().fold(0f32, |a, &x| a.max(x.abs()));
            let peak_db = if peak > 0.0 { 20.0 * (peak as f64).log10() } else { f64::NEG_INFINITY };
            if dur < MIN_DUR {
                Prepared { chunks: Vec::new(), skip: Some(format!("时长 {dur:.2}s < {MIN_DUR}s")) }
            } else if peak_db < SILENCE_PEAK_DB {
                Prepared { chunks: Vec::new(), skip: Some(format!("峰值 {peak_db:.1} dBFS < {SILENCE_PEAK_DB} dBFS（静音）")) }
            } else if dur <= MAX_CHUNK {
                Prepared { chunks: vec![samples], skip: None }
            } else {
                let cuts = ffmpeg.as_ref().map(|f| silence_cuts(f, &wav_path)).unwrap_or_default();
                let chunks = segments(dur, &cuts, MAX_CHUNK)
                    .iter()
                    .map(|&(a, b)| {
                        let i0 = ((a * SR) as usize).min(samples.len());
                        let i1 = ((b * SR) as usize).min(samples.len());
                        samples[i0..i1].to_vec()
                    })
                    .collect();
                Prepared { chunks, skip: None }
            }
        }
    };
    if let Some(t) = tmp {
        let _ = std::fs::remove_file(t);
    }
    res
}
