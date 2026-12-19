//! Qwen3-ASR 音频前端：16k 单声道 f32 → mel [128, n_len]（照 mtmd_audio_preprocessor_qwen3a）。
//! 反射 pad 200 → 400 点 hann(periodic) → DFT 矩阵 → power → Slaney mel → log10(floor 2^-24)
//! → 丢最后一帧 → (max-8) 截断 → (x+4)/4 → 800 帧切窗。

pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
pub const N_MEL: usize = 128;
pub const N_BINS: usize = N_FFT / 2 + 1;
pub const WIN_FRAMES: usize = 800;
/// mtmd_audio_mel_config::mel_floor 默认值 = 2^-24（qwen3a 不覆盖）
pub const MEL_FLOOR: f64 = 5.960464477539063e-08;

pub struct Mel {
    pub n_len: usize,
    pub n_eff: usize,
    pub data: Vec<f32>, // [N_MEL][n_len]
}

fn hann() -> Vec<f32> {
    (0..N_FFT)
        .map(|i| {
            let theta = (2.0 * std::f64::consts::PI * i as f64) / N_FFT as f64;
            (0.5 * (1.0 - (theta as f32).cos() as f64)) as f32
        })
        .collect()
}

fn sincos_tables() -> (Vec<f32>, Vec<f32>) {
    let mut sin_v = vec![0f32; N_FFT];
    let mut cos_v = vec![0f32; N_FFT];
    for i in 0..N_FFT {
        let theta = (2.0 * std::f64::consts::PI * i as f64) / N_FFT as f64;
        sin_v[i] = (theta as f32).sin();
        cos_v[i] = (theta as f32).cos();
    }
    (sin_v, cos_v)
}

fn mel_filterbank(sample_rate: f64, fmin: f64, fmax: f64) -> Vec<f32> {
    // Slaney 标度（librosa 默认）
    let min_log_hz = 1000.0f64;
    let lin_slope = 3.0 / 200.0f64;
    let min_log_mel = min_log_hz * lin_slope;
    let log_step = 6.4f64.ln() / 27.0;
    let hz_to_mel = |f: f64| if f < min_log_hz { f * lin_slope } else { min_log_mel + (f / min_log_hz).ln() / log_step };
    let mel_to_hz = |m: f64| if m < min_log_mel { m / lin_slope } else { min_log_hz * ((m - min_log_mel) * log_step).exp() };

    let bin_hz = sample_rate / N_FFT as f64;
    let m_lo = hz_to_mel(fmin);
    let m_hi = hz_to_mel(fmax);
    let n = N_MEL + 2;
    let mel_pts: Vec<f64> = (0..n).map(|i| m_lo + (m_hi - m_lo) * (i as f64 / (N_MEL + 1) as f64)).collect();
    let hz_pts: Vec<f64> = mel_pts.iter().map(|&m| mel_to_hz(m)).collect();

    let mut f = vec![0f32; N_MEL * N_BINS];
    for m in 0..N_MEL {
        let (f_left, f_center, f_right) = (hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]);
        let denom_l = (f_center - f_left).max(1e-30);
        let denom_r = (f_right - f_center).max(1e-30);
        let enorm = 2.0 / (f_right - f_left).max(1e-30);
        for k in 0..N_BINS {
            let fk = k as f64 * bin_hz;
            let w = if fk >= f_left && fk <= f_center {
                (fk - f_left) / denom_l
            } else if fk > f_center && fk <= f_right {
                (f_right - fk) / denom_r
            } else {
                0.0
            };
            f[m * N_BINS + k] = (w * enorm) as f32;
        }
    }
    f
}

/// 计算整个音频的 mel（不切窗）。samples: 16k 单声道 f32。
pub fn mel_compute(samples: &[f32]) -> Mel {
    let n_samples = samples.len();
    let pad = N_FFT / 2;

    // 反射 pad（同 WhisperFeatureExtractor center=True）
    let mut padded = vec![0f32; n_samples + 2 * pad];
    for i in 0..pad {
        let src = pad as isize - i as isize;
        padded[i] = if (src as usize) < n_samples { samples[src as usize] } else { 0.0 };
    }
    padded[pad..pad + n_samples].copy_from_slice(samples);
    for i in 0..pad {
        let src = n_samples as isize - 2 - i as isize;
        padded[n_samples + pad + i] = if src >= 0 { samples[src as usize] } else { 0.0 };
    }

    let win = hann();
    let (sin_v, cos_v) = sincos_tables();
    let filt = mel_filterbank(16000.0, 0.0, 8000.0);
    // filterbank 重排成交错 f64 对 [(2g, 2g+1)]（值仍是 f32 提升）：一个 k 用 f64x2 同时算两个 m
    // （每个 m 的 k 累加序不变 → 与标量逐位相同）。
    let mut filt2 = vec![0f64; N_MEL * N_BINS];
    for g in 0..N_MEL / 2 {
        for k in 0..N_BINS {
            filt2[(g * N_BINS + k) * 2] = filt[(2 * g) * N_BINS + k] as f64;
            filt2[(g * N_BINS + k) * 2 + 1] = filt[(2 * g + 1) * N_BINS + k] as f64;
        }
    }

    // 把窗口折进 DFT 矩阵：按 k 行交错 f32 对 [re, im]（f32 乘积照旧 → 与旧矩阵逐位相同，读量也不变）
    // → 一个 k 的内积用 f64x2 两条 lane 同时算 re / im（累加序 j=0..399 不变；f32→f64 转换无损）。
    let mut dft = vec![0f32; 2 * N_BINS * N_FFT];
    for k in 0..N_BINS {
        for j in 0..N_FFT {
            let q = (j * k) % N_FFT;
            dft[(k * N_FFT + j) * 2] = win[j] * cos_v[q];
            dft[(k * N_FFT + j) * 2 + 1] = win[j] * sin_v[q];
        }
    }

    let n_len = (padded.len() - N_FFT) / HOP + 1;
    let n_eff = (n_samples / HOP).min(n_len - 1).max(1);
    let mut out = vec![0f32; N_MEL * n_len];
    // 帧并行：每线程一段 t（各帧独立、每列写者唯一 → 数值与串行逐字节相同）
    let nth = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).clamp(1, 16).min(n_len);
    let per = n_len.div_ceil(nth);
    let outp = out.as_mut_ptr() as usize;
    std::thread::scope(|sc| {
        for t0 in (0..n_len).step_by(per) {
            let t1 = (t0 + per).min(n_len);
            let (padded, dft, filt2) = (&padded[..], &dft[..], &filt2[..]);
            sc.spawn(move || {
                let mut power = vec![0f64; N_BINS];
                let mut sums = vec![0f64; N_MEL];
                let mut fr = vec![0f64; N_FFT];
                let dst = outp as *mut f32;
                for t in t0..t1 {
                    let frame = &padded[t * HOP..t * HOP + N_FFT];
                    for j in 0..N_FFT {
                        fr[j] = frame[j] as f64;
                    }
                    dft_power(&fr, dft, &mut power);
                    power_to_mel(&power, filt2, &mut sums);
                    for m in 0..N_MEL {
                        unsafe { *dst.add(m * n_len + t) = (sums[m].max(MEL_FLOOR)).log10() as f32 };
                    }
                }
            });
        }
    });

    // (max-8) 截断 + (x+4)/4（对全部数据，含被丢掉的最后一帧，与 C 一致）
    let mut mmax = f64::NEG_INFINITY;
    for m in 0..N_MEL {
        for t in 0..n_eff {
            mmax = mmax.max(out[m * n_len + t] as f64);
        }
    }
    mmax -= 8.0;
    for v in out.iter_mut() {
        let x = (*v as f64).max(mmax);
        *v = ((x + 4.0) / 4.0) as f32;
    }

    Mel { n_len, n_eff, data: out }
}

/// 一帧的 power spectrum（[N_BINS]）：f64x2 的 re/im 双 lane，两个 k 并行（各 k 的 j 累加序不变
/// → 与标量 `re += dr*frame` 逐位相同）。
#[cfg(target_arch = "aarch64")]
fn dft_power(fr: &[f64], dft: &[f32], power: &mut [f64]) {
    use std::arch::aarch64::*;
    let n = N_FFT;
    let row = |k: usize| &dft[k * n * 2..(k + 1) * n * 2];
    let mut k = 0usize;
    while k + 2 <= N_BINS {
        let (r0, r1) = (row(k), row(k + 1));
        let (mut a0, mut a1) = unsafe { (vdupq_n_f64(0.0), vdupq_n_f64(0.0)) };
        for j in 0..n {
            let f = unsafe { vdupq_n_f64(*fr.get_unchecked(j)) };
            unsafe {
                let d0 = vcvt_f64_f32(vld1_f32(r0.as_ptr().add(j * 2)));
                let d1 = vcvt_f64_f32(vld1_f32(r1.as_ptr().add(j * 2)));
                a0 = vaddq_f64(a0, vmulq_f64(d0, f));
                a1 = vaddq_f64(a1, vmulq_f64(d1, f));
            }
        }
        let mut v0 = [0f64; 2];
        let mut v1 = [0f64; 2];
        unsafe {
            vst1q_f64(v0.as_mut_ptr(), a0);
            vst1q_f64(v1.as_mut_ptr(), a1);
        }
        power[k] = v0[0] * v0[0] + v0[1] * v0[1];
        power[k + 1] = v1[0] * v1[0] + v1[1] * v1[1];
        k += 2;
    }
    if k < N_BINS {
        let r0 = row(k);
        let mut a0 = unsafe { vdupq_n_f64(0.0) };
        for j in 0..n {
            let f = unsafe { vdupq_n_f64(*fr.get_unchecked(j)) };
            unsafe {
                let d0 = vcvt_f64_f32(vld1_f32(r0.as_ptr().add(j * 2)));
                a0 = vaddq_f64(a0, vmulq_f64(d0, f));
            }
        }
        let mut v0 = [0f64; 2];
        unsafe { vst1q_f64(v0.as_mut_ptr(), a0) };
        power[k] = v0[0] * v0[0] + v0[1] * v0[1];
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn dft_power(fr: &[f64], dft: &[f32], power: &mut [f64]) {
    for k in 0..N_BINS {
        let mut re = 0f64;
        let mut im = 0f64;
        for j in 0..N_FFT {
            let (dr, di) = (dft[(k * N_FFT + j) * 2] as f64, dft[(k * N_FFT + j) * 2 + 1] as f64);
            re += dr * fr[j];
            im += di * fr[j];
        }
        power[k] = re * re + im * im;
    }
}

/// mel filterbank 加权：`filt2` 是交错 f64 对（[N_MEL/2][N_BINS][2]），一组 2 个 m 各按 k 顺序累加。
#[cfg(target_arch = "aarch64")]
fn power_to_mel(power: &[f64], filt2: &[f64], sums: &mut [f64]) {
    use std::arch::aarch64::*;
    for g in 0..N_MEL / 2 {
        let row = &filt2[g * N_BINS * 2..(g + 1) * N_BINS * 2];
        let mut acc = unsafe { vdupq_n_f64(0.0) };
        for k in 0..N_BINS {
            let pv = unsafe { vdupq_n_f64(*power.get_unchecked(k)) };
            unsafe {
                acc = vaddq_f64(acc, vmulq_f64(vld1q_f64(row.as_ptr().add(k * 2)), pv));
            }
        }
        let mut s = [0f64; 2];
        unsafe { vst1q_f64(s.as_mut_ptr(), acc) };
        sums[2 * g] = s[0];
        sums[2 * g + 1] = s[1];
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn power_to_mel(power: &[f64], filt2: &[f64], sums: &mut [f64]) {
    for g in 0..N_MEL / 2 {
        let row = &filt2[g * N_BINS * 2..(g + 1) * N_BINS * 2];
        let (mut s0, mut s1) = (0f64, 0f64);
        for k in 0..N_BINS {
            s0 += power[k] * row[k * 2];
            s1 += power[k] * row[k * 2 + 1];
        }
        sums[2 * g] = s0;
        sums[2 * g + 1] = s1;
    }
}

/// 取第 `off` 帧起的一窗（≤800 帧），零补齐到 800 帧；返回 [128][800]（mel-major，= 图的输入布局）。
pub fn mel_window(mel: &Mel, off: usize) -> Vec<f32> {
    let win_eff = WIN_FRAMES.min(mel.n_eff.saturating_sub(off));
    let mut out = vec![0f32; N_MEL * WIN_FRAMES];
    for m in 0..N_MEL {
        let copy_len = win_eff.min(mel.n_len - off);
        out[m * WIN_FRAMES..m * WIN_FRAMES + copy_len]
            .copy_from_slice(&mel.data[m * mel.n_len + off..m * mel.n_len + off + copy_len]);
    }
    out
}

/// 本窗真实 token 数（conv 三次 stride-2 后）：13*整百帧 + 尾块的 ceil3。
pub fn tokens_for_frames(frames: usize) -> usize {
    let n_full = frames / 100;
    let n_tail = frames % 100;
    let tail = if n_tail == 0 { 0 } else { ((n_tail + 1) / 2 + 1) / 2 + 1 } / 2;
    n_full * 13 + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 逐元素的旧实现（与加速版本对拍：bitwise 必须相同）。
    fn dft_power_scalar(fr: &[f64], dft: &[f32], power: &mut [f64]) {
        for k in 0..N_BINS {
            let mut re = 0f64;
            let mut im = 0f64;
            for j in 0..N_FFT {
                re += dft[(k * N_FFT + j) * 2] as f64 * fr[j];
                im += dft[(k * N_FFT + j) * 2 + 1] as f64 * fr[j];
            }
            power[k] = re * re + im * im;
        }
    }

    #[test]
    fn dft_power_bitwise_matches_scalar() {
        let win: Vec<f32> = (0..N_FFT).map(|i| ((i as f32) * 0.0031).sin()).collect();
        let cos_v: Vec<f32> = (0..N_FFT).map(|i| ((i as f32) * 0.0157).cos()).collect();
        let sin_v: Vec<f32> = (0..N_FFT).map(|i| ((i as f32) * 0.0157).sin()).collect();
        let mut dft = vec![0f32; 2 * N_BINS * N_FFT];
        for k in 0..N_BINS {
            for j in 0..N_FFT {
                let q = (j * k) % N_FFT;
                dft[(k * N_FFT + j) * 2] = win[j] * cos_v[q];
                dft[(k * N_FFT + j) * 2 + 1] = win[j] * sin_v[q];
            }
        }
        let mut seed: u32 = 0x5555_aaaa | 1;
        for case in 0..6 {
            let mut fr = vec![0f64; N_FFT];
            for j in 0..N_FFT {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let x = ((seed >> 8) as f32 / 8388608.0) - 1.0;
                fr[j] = match case {
                    0 => 0.0,
                    1 => 1.0,
                    _ => x as f64,
                };
            }
            let (mut a, mut b) = (vec![0f64; N_BINS], vec![0f64; N_BINS]);
            dft_power(&fr, &dft, &mut a);
            dft_power_scalar(&fr, &dft, &mut b);
            for k in 0..N_BINS {
                assert_eq!(a[k].to_bits(), b[k].to_bits(), "case {case} k {k}: {} vs {}", a[k], b[k]);
            }
        }
    }
}
