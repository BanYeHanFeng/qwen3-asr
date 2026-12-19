//! 16k 单声道 s16 WAV → f32 采样（不满足就报错，其他格式由 audio.rs 用 ffmpeg 转进来）。

pub fn read_wav(path: &str) -> Result<Vec<f32>, String> {
    let d = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    if d.len() <= 12 || &d[0..4] != b"RIFF" || &d[8..12] != b"WAVE" {
        return Err(format!("{path}: not a wav"));
    }
    let mut off = 12usize;
    let mut data: Option<(usize, usize)> = None;
    let mut fmt = false;
    while off + 8 <= d.len() {
        let id = &d[off..off + 4];
        let sz = u32::from_le_bytes(d[off + 4..off + 8].try_into().unwrap()) as usize;
        if id == b"fmt " {
            let ch = u16::from_le_bytes(d[off + 10..off + 12].try_into().unwrap());
            let sr = u32::from_le_bytes(d[off + 12..off + 16].try_into().unwrap());
            let bits = u16::from_le_bytes(d[off + 22..off + 24].try_into().unwrap());
            if !(ch == 1 && sr == 16000 && bits == 16) {
                return Err(format!("{path}: wav must be 16k mono s16 (ch {ch} sr {sr} bits {bits})"));
            }
            fmt = true;
        } else if id == b"data" {
            data = Some((off + 8, sz));
        }
        off += 8 + sz + (sz & 1);
    }
    if !fmt {
        return Err(format!("{path}: no fmt chunk"));
    }
    let (d0, n) = data.ok_or_else(|| format!("{path}: no data chunk"))?;
    Ok(d[d0..d0 + n].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect())
}
