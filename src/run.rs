//! 主线：音频 → mel → 逐窗 encoder → 音频 prompt（4 + n_audio + 11 行）→ prefill + greedy decode → 文本。

use crate::detok::Detok;
use crate::enc::EncoderDev;
use crate::gguf::Gguf;
use crate::graph;
use crate::kparams::KpTable;
use crate::llm::{argmax, DraftDev, LlmDev, Row};
use crate::mel;
use crate::session::{Session, SessionConfig};
use crate::tokenizer::Tokenizer;
use std::time::Instant;

/// 音频 prompt 的固定文本行（A 的 dump 实测：4 前缀 + n_audio + 11 后缀）。
pub const ASR_PREFIX: [i32; 4] = [151644, 872, 198, 151669];
pub const ASR_SUFFIX: [i32; 11] = [151670, 3167, 3114, 279, 7699, 13, 151645, 198, 151644, 77091, 198];
/// 可选的 context（热词）turn：`<|im_start|>system\n{ctx}<|im_end|>\n`（官方 context 走 system）。
pub const CTX_HEAD: [i32; 3] = [151644, 8948, 198];
pub const CTX_TAIL: [i32; 2] = [151645, 198];
/// EOG：`<|endoftext|>` / `<|im_end|>`。
pub const EOG: [i32; 2] = [151643, 151645];

/// 常驻引擎：一个 session 里同时驻留 encoder（339+147 MiB）与 LLM（2.06G+35M+4.7M+59M）。
pub struct Asr {
    sess: Session,
    dev: LlmDev,
    enc: EncoderDev,
    detok: Detok,
    tok: Tokenizer,
    /// 投机解码：dflash2 draft（env `QWEN3_ASR_DRAFT=<draft.gguf>` 时启用）。
    draft: Option<DraftDev>,
}

/// draft 的 noise block 里除 anchor 外的 mask token（dflash2 gguf 的 mask_token_id）。
pub const DRAFT_MASK: i32 = 151705;

/// 前端 + encoder 的输出：audio embd 列（列主序，n_audio 列）。
pub struct AudioEmbd {
    pub data: Vec<f32>,
    pub n_audio: usize,
}

impl Asr {
    pub fn new(llm: &str, mmproj: &str) -> Asr {
        let kp = KpTable::new();
        let mut sess = Session::open(SessionConfig { msg_size: 8 * 1024 * 1024 - 8192 }).expect("open session");
        let t = Instant::now();
        let dev = LlmDev::new(&mut sess, llm);
        let enc = EncoderDev::new(&mut sess, mmproj, &kp);
        let dev_mib = (dev.w.size + dev.c.size + dev.io.size + dev.kv.size + enc.w.size + enc.c.size + enc.io.size) / (1024 * 1024);
        crate::einfo!("load {:.0} ms | {} | device {dev_mib} MiB", t.elapsed().as_secs_f64() * 1e3, dev.info());
        let tokens = Gguf::open(llm).tokens;
        let detok = Detok::new(tokens.clone());
        let tok = Tokenizer::new(tokens);
        let draft = std::env::var("QWEN3_ASR_DRAFT").ok().map(|p| {
            let d = DraftDev::new(&mut sess, &p, llm, &dev.w);
            crate::einfo!("{}", d.info());
            d
        });
        Asr { sess, dev, enc, detok, tok, draft }
    }

    /// 投机解码主线：prefill → 每轮 draft block（8 行）+ target verify（8 行）+ 贪心接受。
    /// 位置约定：`anchor` = 位置 `pos` 的 greedy token（上一轮 verify 的接受边界），
    /// draft 提案 d[0..7] 对应位置 pos+1..pos+7，verify 行 i 的 logits 预测位置 pos+i+1。
    fn transcribe_spec(&mut self, samples: &[f32], max_tokens: usize, context: &str) -> (Vec<i32>, String) {
        let (rows, audio, n_ctx) = self.make_prompt(samples, context);
        let n_rows = rows.len();
        let t = Instant::now();
        let logits = self.dev.prefill(&mut self.sess, &rows, &audio.data);
        let pre_ms = t.elapsed().as_secs_f64() * 1e3;
        // 前缀缓存也作用于 draft KV：位置 i 的 draft K/V 是 inject 按位置逐行独立算的（与上下文无关），
        // prefix 相同的请求里 [0, pre) 行的 target tap 逐字节相同 → 两套 KV 的前缀段都留着，只补 tail。
        let pre = self.dev.last_prefix;
        let tail = n_rows - pre;
        crate::elog!(
            "prompt {n_rows} rows (bucket {}, 前缀缓存 {pre} → 算 {tail} 行 / 桶 {}) n_audio {}, ctx {} | prefill {pre_ms:.1} ms | spec on",
            LlmDev::bucket(n_rows),
            LlmDev::bucket(tail),
            audio.n_audio,
            n_ctx
        );
        // prompt 的 tail 行的 3 路 tap → draft KV 位置 pre..n_rows-1
        let t = Instant::now();
        let taps = self.dev.taps(tail as u32);
        {
            let dr = self.draft.as_mut().unwrap();
            dr.inject(&mut self.sess, &taps, tail, pre as u32);
        }
        let mut inj_ms = t.elapsed().as_secs_f64() * 1e3;

        let mut ids: Vec<i32> = Vec::new();
        let mut anchor = argmax(&logits) as i32;
        let mut pos = n_rows as u32;
        let (mut n_rounds, mut n_acc, mut n_prop) = (0usize, 0usize, 0usize);
        let (mut dr_ms, mut ver_ms, mut sel_ms) = (0f64, 0f64, 0f64);
        let mut done = false;
        while !done && !EOG.contains(&anchor) && ids.len() < max_tokens {
            if pos + graph::D_BLK >= graph::D_CTX {
                // draft ctx 到顶：退回普通 decode
                break;
            }
            let t = Instant::now();
            let mut btoks = vec![DRAFT_MASK; graph::D_BLK as usize];
            btoks[0] = anchor;
            let (dtop, gate) = {
                let dr = self.draft.as_mut().unwrap();
                dr.block_top(&mut self.sess, &btoks, pos)
            };
            dr_ms += t.elapsed().as_secs_f64() * 1e3;
            let t_sel = Instant::now();
            let d: Vec<i32> = {
                if std::env::var("QAS_DRAFT_NOSEL").is_ok() {
                    (1..graph::D_BLK as usize).map(|i| dtop[i][0].1).collect()
                } else {
                    self.draft.as_ref().unwrap().selector_walk(&dtop, &gate, anchor)
                }
            };
            sel_ms += t_sel.elapsed().as_secs_f64() * 1e3;

            let t = Instant::now();
            let mut vtoks = Vec::with_capacity(graph::D_BLK as usize);
            vtoks.push(anchor);
            vtoks.extend_from_slice(&d);
            let am = self.dev.verify_argmax(&mut self.sess, &vtoks, pos);
            ver_ms += t.elapsed().as_secs_f64() * 1e3;

            let t = Instant::now();
            let mut k = 0usize;
            while k < d.len() && am[k] == d[k] {
                k += 1;
            }
            let next = am[k];
            n_rounds += 1;
            n_acc += k;
            n_prop += d.len();
            // emit：anchor（位置 pos）+ 接受的 d[0..k]（位置 pos+1..pos+k）
            if ids.len() < max_tokens {
                ids.push(anchor);
            }
            for j in 0..k {
                if ids.len() >= max_tokens || EOG.contains(&d[j]) {
                    done = true;
                    break;
                }
                ids.push(d[j]);
            }
            if done {
                break;
            }
            if std::env::var("QAS_SPEC_DBG").is_ok() && k < d.len() {
                // 拒绝位置 k：真实 token（verify argmax）在 draft top-K 候选里的排名（-1 = 不在候选里）
                let cand = &dtop[k + 1];
                let rank = cand.iter().position(|&(_, id)| id == am[k]).map_or(-1i32, |p| p as i32);
                let chose = cand.iter().position(|&(_, id)| id == d[k]).map_or(-1i32, |p| p as i32);
                crate::elog!("  [rej] pos {} rank {rank} chose {chose}", k + 1);
            }
            if std::env::var("QAS_SEL_DBG").is_ok() {
                let sc = self.draft.as_ref().unwrap().selector_scores(&dtop, &gate, anchor, &d);
                for (idx, cs) in sc.iter().enumerate() {
                    let s: Vec<String> = cs.iter().map(|(id, u, dot)| format!("{id}:{u:.2}:{dot:.2}")).collect();
                    crate::elog!("  [sel] {} {} {}", idx + 1, am[idx], s.join(" "));
                }
            }
            let t_after_acc = t.elapsed().as_secs_f64() * 1e3;
            // 本轮接受的位置 pos..pos+k 的 target tap → draft KV（只读用得上的 k+1 行）
            let tp = self.dev.taps((k + 1) as u32);
            let t_after_taps = t.elapsed().as_secs_f64() * 1e3;
            let nr = k + 1;
            {
                let dr = self.draft.as_mut().unwrap();
                dr.inject(&mut self.sess, &tp, nr, pos);
            }
            let t_inj = t.elapsed().as_secs_f64() * 1e3;
            inj_ms += t_inj;
            if std::env::var("QAS_SPEC_DBG").is_ok() {
                crate::elog!(
                    "  [dbg] k {k}/{} | accept {:.2} | taps {:.2} | inject {:.2} ms",
                    d.len(),
                    t_after_acc,
                    t_after_taps - t_after_acc,
                    t_inj - t_after_taps
                );
            }
            pos += k as u32 + 1;
            anchor = next;
        }
        // 收尾：若因上限退出且还没到 EOG，用普通 decode 续（罕见：仅 ctx 满）
        while !done && !EOG.contains(&anchor) && ids.len() < max_tokens && pos + 1 < graph::LLM_CTX as u32 {
            ids.push(anchor);
            let t = Instant::now();
            let lg = self.dev.decode(&mut self.sess, anchor, pos);
            dr_ms += t.elapsed().as_secs_f64() * 1e3;
            anchor = argmax(&lg) as i32;
            pos += 1;
        }
        if n_rounds > 0 {
            crate::elog!(
                "spec: {n_rounds} 轮 | 接受 {n_acc}/{n_prop} ({:.1}%) | mean len {:.2} | 发射 {} token | draft {:.1} ms/轮 verify {:.1} ms/轮 inject {:.1} ms/轮 selector {:.1} ms/轮",
                if n_prop > 0 { 100.0 * n_acc as f64 / n_prop as f64 } else { 0.0 },
                if n_rounds > 0 { (n_acc as f64 + n_rounds as f64) / n_rounds as f64 } else { 0.0 },
                ids.len(),
                dr_ms / n_rounds as f64,
                ver_ms / n_rounds as f64,
                inj_ms / n_rounds as f64,
                sel_ms / n_rounds as f64
            );
        }
        let text = self.detok.decode(&ids);
        crate::elog!("raw: {}", flat(&text));
        (ids, text)
    }

    /// 前端 + encoder → prompt 行；返回 (rows, audio, context token 数)。
    fn make_prompt(&mut self, samples: &[f32], context: &str) -> (Vec<Row>, AudioEmbd, usize) {
        let audio = encode(&mut self.enc, &mut self.sess, samples);
        let n_fixed = CTX_HEAD.len() + CTX_TAIL.len() + ASR_PREFIX.len() + ASR_SUFFIX.len();
        let room = (graph::LLM_MAX_L as usize).saturating_sub(n_fixed + audio.n_audio);
        let mut ctx = if context.trim().is_empty() { Vec::new() } else { self.tok.encode(context) };
        let n_ctx = ctx.len();
        if n_ctx > room {
            ctx.truncate(room);
            crate::elog!("context {n_ctx} tokens → 截断到 {room}（桶上限 {}）", graph::LLM_MAX_L);
        }
        let rows = prompt_rows_ctx(audio.n_audio, &ctx);
        (rows, audio, n_ctx)
    }

    /// 一整段音频（≤30 s，≤4 窗）：前端 → 逐窗 encoder → prefill → greedy decode → 原文（含 `<asr_text>`）。
    /// `context` 非空时插一个 system turn（热词/背景信息）；超长自动截断到桶上限内。
    pub fn transcribe(&mut self, samples: &[f32], max_tokens: usize, context: &str) -> (Vec<i32>, String) {
        if self.draft.is_some() {
            return self.transcribe_spec(samples, max_tokens, context);
        }
        let (rows, audio, n_ctx) = self.make_prompt(samples, context);
        let n_rows = rows.len();
        let t = Instant::now();
        let mut logits = self.dev.prefill(&mut self.sess, &rows, &audio.data);
        let pre = self.dev.last_prefix;
        crate::elog!(
            "prompt {n_rows} rows (bucket {}, 前缀缓存 {pre} → 算 {} 行 / 桶 {}) n_audio {}, ctx {} | prefill {:.1} ms",
            LlmDev::bucket(n_rows),
            n_rows - pre,
            LlmDev::bucket(n_rows - pre),
            audio.n_audio,
            n_ctx,
            t.elapsed().as_secs_f64() * 1e3
        );

        let mut ids: Vec<i32> = Vec::new();
        let mut tok = argmax(&logits) as i32;
        let mut dec_ms = 0f64;
        while !EOG.contains(&tok) && ids.len() < max_tokens {
            ids.push(tok);
            let pos = n_rows + ids.len() - 1;
            if pos + 1 >= graph::LLM_CTX as usize {
                break;
            }
            let t = Instant::now();
            logits = self.dev.decode(&mut self.sess, tok, pos as u32);
            dec_ms += t.elapsed().as_secs_f64() * 1e3;
            tok = argmax(&logits) as i32;
        }
        if !ids.is_empty() {
            crate::elog!("decode {} steps: {:.2} ms/step", ids.len(), dec_ms / ids.len() as f64);
        }
        let text = self.detok.decode(&ids);
        crate::elog!("raw: {}", flat(&text));
        (ids, text)
    }
}

/// 前端 + encoder：整段音频 → audio embd 列（每窗一次 encoder，取前 n_real 列）。
pub fn encode(enc: &mut EncoderDev, sess: &mut Session, samples: &[f32]) -> AudioEmbd {
    let t_mel = Instant::now();
    let m = mel::mel_compute(samples);
    let mel_ms = t_mel.elapsed().as_secs_f64() * 1e3;
    let n_win = m.n_eff.div_ceil(mel::WIN_FRAMES).max(1);
    crate::elog!(
        "audio {:.2} s / {} samples, mel {} frames (n_len {}), mel {mel_ms:.1} ms, {n_win} window(s)",
        samples.len() as f64 / 16000.0,
        samples.len(),
        m.n_eff,
        m.n_len
    );
    let mut data: Vec<f32> = Vec::new();
    for w in 0..n_win {
        let off = w * mel::WIN_FRAMES;
        let frames = mel::WIN_FRAMES.min(m.n_eff - off);
        let n_real = mel::tokens_for_frames(frames);
        let win = mel::mel_window(&m, off);
        let t = Instant::now();
        let proj = enc.run(sess, &win, n_real);
        crate::elog!("encoder window {w}: frames {frames} -> {n_real} tokens, {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        data.extend_from_slice(&proj[..n_real * graph::ENC_PROJ as usize]);
    }
    let n_audio = data.len() / graph::ENC_PROJ as usize;
    AudioEmbd { data, n_audio }
}

/// 音频 prompt 的 Row 序列。
pub fn prompt_rows(n_audio: usize) -> Vec<Row> {
    prompt_rows_ctx(n_audio, &[])
}

/// 同上，但 `ctx` 非空时先放一个 system turn：`<|im_start|>system\n{ctx}<|im_end|>\n`。
pub fn prompt_rows_ctx(n_audio: usize, ctx: &[i32]) -> Vec<Row> {
    let mut rows: Vec<Row> = Vec::new();
    if !ctx.is_empty() {
        rows.extend(CTX_HEAD.iter().map(|&t| Row::Tok(t)));
        rows.extend(ctx.iter().map(|&t| Row::Tok(t)));
        rows.extend(CTX_TAIL.iter().map(|&t| Row::Tok(t)));
    }
    rows.extend(ASR_PREFIX.iter().map(|&t| Row::Tok(t)));
    rows.extend((0..n_audio as u32).map(Row::Aud));
    rows.extend(ASR_SUFFIX.iter().map(|&t| Row::Tok(t)));
    rows
}

/// 日志里单行化（文本里万一有换行会把一行日志拆碎）。
pub fn flat(s: &str) -> String {
    s.replace('\n', "\\n").replace('\r', "")
}

/// 只保留 `<asr_text>` 之后的文本（A 的 wrapper 口径）；没有这个标记就原样返回。
pub fn body(raw: &str) -> String {
    raw.split_once("<asr_text>").map(|(_, t)| t).unwrap_or(raw).trim().to_string()
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30ff | 0x3400..=0x9fff | 0xf900..=0xfaff | 0xac00..=0xd7af)
}

/// 多段拼接：两侧都不是 CJK 才补空格（照 A 的 wrapper）。
pub fn join_texts(texts: &[String]) -> String {
    let mut out = String::new();
    for t in texts {
        let t = t.trim();
        if t.is_empty() {
            continue;
        }
        if let (Some(last), Some(first)) = (out.chars().last(), t.chars().next()) {
            if !is_cjk(last) && !is_cjk(first) {
                out.push(' ');
            }
        }
        out += t;
    }
    out
}
