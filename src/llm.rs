//! LLM 设备侧运行器：权重/计算/IO/KV 四个 buffer，prefill 桶图与 decode 图共用。
//! 一个请求 = 1 次 prefill（embd 由 text 反量化行 + encoder 的 audio 行拼成）+ N 次 decode。
//! 投机解码加一条路：verify 图一次吃 m 行（m ≤ LLM_VERIFY_M）出 m 组 logits。

use crate::gguf::*;
use crate::graph::{self, Batch, DraftGraph, LlmGraph};
use crate::htp::*;
use crate::kparams::KpTable;
use crate::session::{Buffer, Session};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};

/// decode / verify / draft-main 的 KV 视图档位。
pub const DEC_NKV: [u32; 3] = [256, 512, 1024];

/// 取第一个 ≥ need 的档（768 没有图 → 1024；多出的 KV 行被掩码置 -inf，数值等价）。
pub fn nkv_bucket(need: u32) -> u32 {
    DEC_NKV.iter().copied().find(|&b| b >= need).unwrap_or(DEC_NKV[DEC_NKV.len() - 1])
}

/// prefill 最小桶（32 桶过不了 HMX 流水线的 m>32 快路径，反而更慢）。
pub const PREFILL_MIN_L: u32 = 64;
/// 前缀缓存的最小前缀长度（无热词 = 4：只缓存 ASR 的 4 个 prompt 前缀 token，换桶反而改数不值当）。
pub const PREFIX_MIN_TOKS: usize = 8;

/// prefill 的一行：text token id 或 audio embd 列号。
pub enum Row {
    Tok(i32),
    Aud(u32),
}

/// token_embd 单行反量化（按需从 gguf 读，不整表驻留）。
struct TokenEmbd {
    file: std::fs::File,
    base: u64,
    row_bytes: usize,
    ty: u32,
}

impl TokenEmbd {
    fn open(path: &str) -> TokenEmbd {
        let g = Gguf::open(path);
        let ti = *g.index.get("token_embd.weight").expect("token_embd.weight");
        let t = &g.tensors[ti];
        assert!(matches!(t.ty, HTP_TYPE_Q8_0 | HTP_TYPE_Q4_K | HTP_TYPE_IQ4_XS), "token_embd type {} unsupported", t.ty);
        let row_bytes = graph::htp_row_bytes(t.ty, t.ne[0] as u32) as usize;
        TokenEmbd { file: std::fs::File::open(path).expect("open llm"), base: g.data_offset + t.offset, row_bytes, ty: t.ty }
    }

    fn read_row(&mut self, id: i32, out: &mut [u8]) {
        let off = self.base + id as u64 * self.row_bytes as u64;
        self.file.seek(SeekFrom::Start(off)).expect("seek token_embd");
        self.file.read_exact(&mut out[..self.row_bytes]).expect("read token_embd");
    }

    /// 一行 token_embd 的原始字节 → f32 小端字节（8192 B）。
    fn dequant_row(&self, qrow: &[u8], dst: &mut [u8]) {
        match self.ty {
            HTP_TYPE_Q8_0 => {
                for b in 0..2048 / 32 {
                    let scale = half_to_f32(u16::from_le_bytes([qrow[b * 34], qrow[b * 34 + 1]]));
                    for j in 0..32 {
                        let q = qrow[b * 34 + 2 + j] as i8 as f32;
                        dst[(b * 32 + j) * 4..(b * 32 + j) * 4 + 4].copy_from_slice(&(q * scale).to_le_bytes());
                    }
                }
            }
            HTP_TYPE_Q4_K => {
                for b in 0..2048 / 256 {
                    let blk = &qrow[b * 144..(b + 1) * 144];
                    let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let dmin = half_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                    let sc = &blk[4..16];
                    let qs = &blk[16..144];
                    for g in 0..4 {
                        for half in 0..2 {
                            let j = 2 * g + half;
                            let (s, m) = if j < 4 {
                                (sc[j] & 63, sc[j + 4] & 63)
                            } else {
                                ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4))
                            };
                            let dl = d * s as f32;
                            let ml = dmin * m as f32;
                            for l in 0..32 {
                                let q = if half == 0 { qs[g * 32 + l] & 0x0F } else { qs[g * 32 + l] >> 4 };
                                let v = dl * q as f32 - ml;
                                let o = (b * 256 + g * 64 + half * 32 + l) * 4;
                                dst[o..o + 4].copy_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                }
            }
            HTP_TYPE_IQ4_XS => {
                const KV: [f32; 16] = [
                    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
                    1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0,
                ];
                for b in 0..2048 / 256 {
                    let blk = &qrow[b * 136..(b + 1) * 136];
                    let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                    let sl = &blk[4..8];
                    let qs = &blk[8..136];
                    for ib in 0..8 {
                        let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32
                            | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                        let dl = d * (ls - 32) as f32;
                        for j in 0..16 {
                            let q = qs[ib * 16 + j];
                            let o = (b * 256 + ib * 32 + j) * 4;
                            let v0 = dl * KV[(q & 0x0f) as usize];
                            let v1 = dl * KV[(q >> 4) as usize];
                            dst[o..o + 4].copy_from_slice(&v0.to_le_bytes());
                            dst[o + 64..o + 68].copy_from_slice(&v1.to_le_bytes());
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }
}

pub struct LlmDev {
    pub w: Buffer,
    pub c: Buffer,
    pub io: Buffer,
    pub kv: Buffer,
    graphs: HashMap<(u32, u32), (LlmGraph, Batch)>, // (桶宽 M, KV 视图宽度 n_kv) → prefill 图
    decs: HashMap<u32, (LlmGraph, Batch)>,          // n_kv = 256/512/1024 → decode 图
    verifies: HashMap<u32, (LlmGraph, Batch)>, // n_kv → verify 图（固定 LLM_VERIFY_M 行，惰性建）
    embd: TokenEmbd,
    ws: graph::WeightSet,
    kp: KpTable,
    prefix: Vec<i32>, // 前缀缓存：KV 行 [0, prefix.len()) 对这段 token 有效
    pub last_prefix: usize,
    /// 关掉前缀缓存（`s26-draft` 这类逐行对拍的诊断命令用；serve/run 的投机路径也用缓存）。
    pub no_prefix: bool,
    prefill_bytes: u64,
    dec_bytes: u64,
    logits_buf: Vec<f32>,
}

impl LlmDev {
    /// 载入 llm 权重，建全部 prefill 桶 + decode 图，分配设备 buffer。
    pub fn new(sess: &mut Session, llm: &str) -> LlmDev {
        let mut ws = graph::WeightSet::new();
        ws.add_gguf(llm);
        let kp = KpTable::new();
        let mut w = Buffer::new(&sess.drv, sess.domain_id, ws.data.len(), true).expect("alloc llm weights");
        w.as_mut_slice()[..ws.data.len()].copy_from_slice(&ws.data);
        let mut compute_bytes = 0u64;
        let mut graphs = HashMap::new();
        for l in (PREFILL_MIN_L..=graph::LLM_MAX_L).step_by(32) {
            let g = graph::build_prefill(&ws, &kp, l);
            g.built.require_kp();
            compute_bytes = compute_bytes.max(g.built.compute_bytes);
            graphs.insert((l, graph::n_kv_for(l)), g);
        }
        let mut decs = HashMap::new();
        for n_kv in DEC_NKV {
            let g = graph::build_decode(&ws, &kp, n_kv);
            g.built.require_kp();
            compute_bytes = compute_bytes.max(g.built.compute_bytes);
            decs.insert(n_kv, g);
        }
        let mut c = Buffer::new(&sess.drv, sess.domain_id, compute_bytes as usize + 4096, true).expect("alloc llm compute");
        c.as_mut_slice().fill(0);
        let mut io = Buffer::new(&sess.drv, sess.domain_id, graph::LLM_IO_BYTES as usize, true).expect("alloc llm io");
        io.as_mut_slice().fill(0);
        let kv_bytes = (graph::KV_LAYER_BYTES * 2 * graph::LLM_LAYERS as u64) as usize;
        let mut kv = Buffer::new(&sess.drv, sess.domain_id, kv_bytes, true).expect("alloc kv");
        kv.as_mut_slice().fill(0);
        let bufs = [&w, &c, &io, &kv];
        let mut graphs2 = HashMap::new();
        for (key, g) in graphs {
            let r = Batch::new(&g.built, &bufs);
            graphs2.insert(key, (g, r));
        }
        let mut decs2 = HashMap::new();
        for (n_kv, g) in decs {
            let r = Batch::new(&g.built, &bufs);
            decs2.insert(n_kv, (g, r));
        }
        let prefill_bytes = compute_bytes;
        let dec_bytes = decs2[&DEC_NKV[0]].0.built.compute_bytes;
        ws.data = Vec::new(); // 只要张量描述符（惰性建图用），权重已在设备 buffer 里
        LlmDev {
            w,
            c,
            io,
            kv,
            graphs: graphs2,
            decs: decs2,
            verifies: HashMap::new(),
            embd: TokenEmbd::open(llm),
            ws,
            kp,
            prefix: Vec::new(),
            last_prefix: 0,
            no_prefix: false,
            prefill_bytes,
            dec_bytes,
            logits_buf: Vec::new(),
        }
    }

    pub fn info(&self) -> String {
        format!(
            "llm: {} prefill buckets, compute {} KiB (decode {} KiB), io {} KiB, kv {} MiB",
            self.graphs.len(),
            self.prefill_bytes / 1024,
            self.dec_bytes / 1024,
            graph::LLM_IO_BYTES / 1024,
            self.kv.size / (1024 * 1024)
        )
    }

    /// 桶宽：round_up(rows, 32)，下限 `PREFILL_MIN_L`。
    pub fn bucket(n_rows: usize) -> u32 {
        ((n_rows as u32).div_ceil(32) * 32).max(PREFILL_MIN_L)
    }

    pub fn prefill_graph(&self, l: u32) -> &LlmGraph {
        &self.graphs[&(l, graph::n_kv_for(l))].0
    }

    /// 取 (M, n_kv) 的 prefill 图；前缀缓存需要的新形状就地建（kp 表已覆盖，compute 与同 M 的桶一致）。
    fn ensure_prefill(&mut self, m: u32, n_kv: u32) {
        if self.graphs.contains_key(&(m, n_kv)) {
            return;
        }
        let g = graph::build_prefill_shape(&self.ws, &self.kp, m, n_kv);
        g.built.require_kp();
        assert!(
            g.built.compute_bytes <= self.prefill_bytes,
            "prefill ({m},{n_kv}) compute {} > {}",
            g.built.compute_bytes,
            self.prefill_bytes
        );
        let bufs = [&self.w, &self.c, &self.io, &self.kv];
        let r = Batch::new(&g.built, &bufs);
        self.graphs.insert((m, n_kv), (g, r));
    }

    /// prefill：io 里的 embd（text 行反量化 + audio 行列拷贝）、pos、mask、kv 索引、out_ids。
    /// 前缀缓存：开头那串 Tok 行（system turn + 4 前缀）若与缓存逐 token 相同，KV 行 [0, p) 直接复用，
    /// 只补算后面的行（pos / kv 索引按绝对位置给，掩码宽度按「前缀 + 总行数」取）。
    pub fn prefill(&mut self, sess: &mut Session, rows: &[Row], audio: &[f32]) -> Vec<f32> {
        let m = rows.len();
        let lead: Vec<i32> = rows
            .iter()
            .take_while(|r| matches!(r, Row::Tok(_)))
            .map(|r| match *r {
                Row::Tok(t) => t,
                _ => unreachable!(),
            })
            .collect();
        let common = self.prefix.iter().zip(lead.iter()).take_while(|(a, b)| a == b).count();
        // 只有「缓存整段都命中」、后面还有要算的行、且前缀够长（无热词时只有 4 个 prompt 前缀 token，
        // 不值得为它换桶）时才用缓存；全是 Tok 的 prompt（测试/无音频）照旧整算。
        let no_pre = self.no_prefix;
        let p = if !no_pre && common >= PREFIX_MIN_TOKS && common == self.prefix.len() && common < m { common } else { 0 };
        self.last_prefix = p;
        let tail = m - p;
        let l = Self::bucket(tail);
        assert!(l <= graph::LLM_MAX_L, "prompt {m} rows > max bucket {}（一段音频不能超过 30 s）", graph::LLM_MAX_L);
        let n_kv = graph::n_kv_for(m as u32);
        self.ensure_prefill(l, n_kv);
        let n_kv = n_kv as usize;
        let io = self.io.as_mut_slice();
        // embd（只填要算的行，从 0 起）
        let eb = graph::LLM_IO_EMBD as usize;
        io[eb..eb + l as usize * 8192].fill(0);
        let mut qrow = vec![0u8; self.embd.row_bytes];
        for (i, r) in rows[p..].iter().enumerate() {
            let dst = &mut io[eb + i * 8192..eb + (i + 1) * 8192];
            match *r {
                Row::Tok(id) => {
                    self.embd.read_row(id, &mut qrow);
                    self.embd.dequant_row(&qrow, dst);
                }
                Row::Aud(k) => {
                    let k = k as usize * 2048;
                    for i in 0..2048 {
                        dst[i * 4..i * 4 + 4].copy_from_slice(&audio[k + i].to_le_bytes());
                    }
                }
            }
        }
        // mask [n_kv, l]：query 行 i 的绝对位置是 p+i，KV 行 j <= p+i 有效；
        // 桶里多出来的行（i >= tail）掩码拷最后一行真实查询（j <= p+tail-1）——
        // FA 的 V 量化 scale 按「块内至少对一个查询行有效」的行数算，这样它只由真实行决定，
        // 结果与桶宽/前缀缓存都不再有关（否则 padding 行会把后面没写过的 KV 行也拉进 scale）。
        let mo = graph::LLM_IO_MASK as usize;
        for i in 0..l as usize {
            let qpos = p + i.min(tail - 1);
            for j in 0..n_kv {
                let v: u16 = if j <= qpos { 0 } else { 0xfc00 };
                io[mo + (i * n_kv + j) * 2..mo + (i * n_kv + j) * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        // pos 4 段（t/h/w/e）：text = [p,p,p,0]，audio = [p,p,p,p]（绝对位置）
        let po = graph::LLM_IO_POS as usize;
        io[po..po + l as usize * 16].fill(0);
        for i in 0..tail.min(l as usize) {
            let abs = p + i;
            let e = if matches!(rows[abs], Row::Aud(_)) { abs as i32 } else { 0 };
            for (s, v) in [abs as i32, abs as i32, abs as i32, e].iter().enumerate() {
                let o = po + (s * l as usize + i) * 4;
                io[o..o + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let ko = graph::LLM_IO_KIDX as usize;
        let vo = graph::LLM_IO_VIDX as usize;
        for i in 0..l as usize {
            let v = ((p + i) as i64).to_le_bytes();
            io[ko + i * 8..ko + i * 8 + 8].copy_from_slice(&v);
            io[vo + i * 8..vo + i * 8 + 8].copy_from_slice(&v);
        }
        let oo = graph::LLM_IO_OUTIDS as usize;
        io[oo..oo + 4].copy_from_slice(&((tail as i32 - 1).to_le_bytes()));
        self.graphs[&(l, n_kv as u32)].1.run(sess);
        if lead.len() >= p && !no_pre {
            self.prefix = lead;
        }
        self.read_logits()
    }

    /// 取 n_kv 档的 verify 图（惰性建）。
    fn ensure_verify(&mut self, n_kv: u32) {
        if self.verifies.contains_key(&n_kv) {
            return;
        }
        let g = graph::build_verify(&self.ws, &self.kp, graph::LLM_VERIFY_M, n_kv);
        g.built.require_kp();
        assert!(
            g.built.compute_bytes <= self.prefill_bytes,
            "verify (m={},n_kv={n_kv}) compute {} > {}",
            graph::LLM_VERIFY_M,
            g.built.compute_bytes,
            self.prefill_bytes
        );
        let bufs = [&self.w, &self.c, &self.io, &self.kv];
        let r = Batch::new(&g.built, &bufs);
        self.verifies.insert(n_kv, (g, r));
    }

    /// verify：≤LLM_VERIFY_M 个候选 token 一次前向，行 i 在绝对位置 pos+i，掩码只由绝对位置决定
    /// （行 i 看见 0..=pos+i）。返回每组 logits（行 i 的 logits 预测 pos+i+1 的 token）。
    /// 图固定 LLM_VERIFY_M 行：不足的尾部用最后一个 token 占位（causal 掩码下不影响前面的行，
    /// 多写的 KV 行在真位置用过之前必被后面的 verify/decode 重写）。
    pub fn verify(&mut self, sess: &mut Session, tokens: &[i32], pos: u32) -> Vec<Vec<f32>> {
        let n_in = tokens.len();
        self.verify_run(sess, tokens, pos);
        self.read_logits_rows(n_in as u32)
    }

    /// verify 只取每行 argmax（投机接受用）：不把 8 行 logits 拷出来，直接在 IO 区上求。
    pub fn verify_argmax(&mut self, sess: &mut Session, tokens: &[i32], pos: u32) -> Vec<i32> {
        let n_in = tokens.len();
        let dbg = std::env::var("QAS_TIME").is_ok();
        let t = std::time::Instant::now();
        self.verify_run(sess, tokens, pos);
        let t_run = t.elapsed().as_secs_f64() * 1e3;
        let t2 = std::time::Instant::now();
        let w = graph::LLM_VOCAB as usize;
        // 一次 memcpy 把 n_in×608 KB 的 logits 拉进本地（rpcmem 逐元素/反复读慢），再本地求 argmax
        let n = n_in * w;
        self.logits_buf.clear();
        self.logits_buf.extend_from_slice(f32_block(&self.io.as_slice()[graph::LLM_IO_LOGITS as usize..][..n * 4]));
        let t_copy = t2.elapsed().as_secs_f64() * 1e3;
        let t3 = std::time::Instant::now();
        let r = self.logits_buf.chunks_exact(w).take(n_in).map(|row| argmax(row) as i32).collect();
        if dbg {
            crate::elog!(
                "  [time] verify run {t_run:.2} copy {t_copy:.2} argmax {:.2} ms",
                t3.elapsed().as_secs_f64() * 1e3
            );
        }
        r
    }

    fn verify_run(&mut self, sess: &mut Session, tokens: &[i32], pos: u32) {
        let tt = std::time::Instant::now();
        let n_in = tokens.len();
        let m = graph::LLM_VERIFY_M;
        assert!(n_in > 0 && n_in as u32 <= m, "verify 行数 {n_in} 超范围");
        assert!(pos + m <= graph::LLM_CTX, "context full");
        let n_kv = nkv_bucket((pos + m).div_ceil(256) * 256);
        self.ensure_verify(n_kv);
        let io = self.io.as_mut_slice();
        let eb = graph::LLM_IO_EMBD as usize;
        io[eb..eb + m as usize * 8192].fill(0);
        let mut qrow = vec![0u8; self.embd.row_bytes];
        for i in 0..m as usize {
            let t = tokens[i.min(n_in - 1)];
            let dst = &mut io[eb + i * 8192..eb + (i + 1) * 8192];
            self.embd.read_row(t, &mut qrow);
            self.embd.dequant_row(&qrow, dst);
        }
        // 掩码：行 i 的绝对位置 pos+i，其 KV 可见 0..=pos+i
        let mo = graph::LLM_IO_MASK as usize;
        for i in 0..m as usize {
            let qpos = pos as usize + i;
            for j in 0..n_kv as usize {
                let v: u16 = if j <= qpos { 0 } else { 0xfc00 };
                io[mo + (i * n_kv as usize + j) * 2..mo + (i * n_kv as usize + j) * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        // pos 4 段（t/h/w/e）：verify 只吃 text token
        let po = graph::LLM_IO_POS as usize;
        io[po..po + m as usize * 16].fill(0);
        for i in 0..m as usize {
            let p = pos as i32 + i as i32;
            for (s, v) in [p, p, p, 0].iter().enumerate() {
                let o = po + (s * m as usize + i) * 4;
                io[o..o + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let ko = graph::LLM_IO_KIDX as usize;
        let vo = graph::LLM_IO_VIDX as usize;
        for i in 0..m as usize {
            let v = (pos as i64 + i as i64).to_le_bytes();
            io[ko + i * 8..ko + i * 8 + 8].copy_from_slice(&v);
            io[vo + i * 8..vo + i * 8 + 8].copy_from_slice(&v);
        }
        let prep = tt.elapsed().as_secs_f64() * 1e3;
        let tq = std::time::Instant::now();
        self.verifies[&n_kv].1.run(sess);
        if std::env::var("QAS_TIME").is_ok() {
            crate::elog!("  [time2] verify prep {prep:.2} submit {:.2} ms n_kv {n_kv}", tq.elapsed().as_secs_f64() * 1e3);
        }
    }

    /// decode 一步：token 在位置 pos（KV 已到 pos）。
    pub fn decode(&mut self, sess: &mut Session, token: i32, pos: u32) -> Vec<f32> {
        assert!(pos < graph::LLM_CTX, "context full");
        let io = self.io.as_mut_slice();
        let eb = graph::LLM_IO_EMBD as usize;
        io[eb..eb + 4].copy_from_slice(&token.to_le_bytes());
        let oo = graph::LLM_IO_OUTIDS as usize;
        io[oo..oo + 4].copy_from_slice(&0i32.to_le_bytes());
        let po = graph::LLM_IO_POS as usize;
        let p = pos as i32;
        for (s, v) in [p, p, p, 0].iter().enumerate() {
            io[po + s * 4..po + s * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let ko = graph::LLM_IO_KIDX as usize;
        let vo = graph::LLM_IO_VIDX as usize;
        let v = (pos as i64).to_le_bytes();
        io[ko..ko + 8].copy_from_slice(&v);
        io[vo..vo + 8].copy_from_slice(&v);
        // n_kv 按 A 的口径取 round_up(已填位置, 256)（256/512/1024 三档）
        let n_kv = nkv_bucket((pos + 1).div_ceil(256) * 256);
        let mo = graph::LLM_IO_MASK as usize;
        for j in 0..n_kv as usize {
            let m: u16 = if j as u32 <= pos { 0 } else { 0xfc00 };
            io[mo + j * 2..mo + j * 2 + 2].copy_from_slice(&m.to_le_bytes());
        }
        self.decs.get(&n_kv).unwrap_or_else(|| panic!("no decode graph for n_kv {n_kv}")).1.run(sess);
        self.read_logits()
    }

    /// 最后一次 target 前向的 3 路 hidden tap（层输入，顺序 = `graph::LLM_TAP_LAYERS`）。
    /// 第 k 路是「行主序」的 [2048, rows] f32（每 2048 个 f32 一行，行 i = 位置 i 的 hidden）。
    /// 行数由调用方给：prefill = 本次要算的行、verify = LLM_VERIFY_M、decode = 1。
    pub fn taps(&self, rows: u32) -> Vec<Vec<f32>> {
        let row = graph::LLM_EMBD as usize * 4;
        (0..graph::LLM_TAP_LAYERS.len())
            .map(|k| {
                let lo = (graph::LLM_IO_TAP + k as u64 * graph::LLM_TAP_BYTES) as usize;
                f32_block(&self.io.as_slice()[lo..lo + rows as usize * row]).to_vec()
            })
            .collect()
    }

    fn read_logits_rows(&self, rows: u32) -> Vec<Vec<f32>> {
        let w = graph::LLM_VOCAB as usize;
        (0..rows as usize)
            .map(|i| f32_block(&self.io.as_slice()[graph::LLM_IO_LOGITS as usize + i * w * 4..][..w * 4]).to_vec())
            .collect()
    }

    fn read_logits(&self) -> Vec<f32> {
        f32_block(&self.io.as_slice()[graph::LLM_IO_LOGITS as usize..][..graph::LLM_VOCAB as usize * 4]).to_vec()
    }
}

/// rpcmem 读很慢：整块 f32 拷（little-endian 主机），别逐元素 `chunks_exact(4)`（4.8 MB 要 3–5 ms）。
fn f32_block(s: &[u8]) -> &[f32] {
    assert!(s.len() % 4 == 0);
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const f32, s.len() / 4) }
}

/// selector 的候选数（draft gguf 的 `dflash.selector_top_k`）。
pub const SEL_K: usize = 16;
/// selector 的秩（`dflash.selector_rank`；predecessor / successor 两张表的行宽）。
pub const SEL_RANK: usize = 256;

/// 一行 logits 的 top-K（值降序、值相等时下标升序）：块 max（NEON）+ 只对候选块精确插入。
pub fn top_k(v: &[f32], k: usize) -> Vec<(f32, i32)> {
    const B: usize = 64;
    let n = v.len();
    let mut top: Vec<(f32, i32)> = vec![(f32::MIN, i32::MAX); k];
    if n == 0 {
        return top;
    }
    // (值降序, 下标升序)
    fn better(a: (f32, i32), b: (f32, i32)) -> bool {
        a.0 > b.0 || (a.0 == b.0 && a.1 < b.1)
    }
    fn insert(top: &mut [(f32, i32)], x: (f32, i32)) {
        let k = top.len();
        if !better(x, top[k - 1]) {
            return;
        }
        let mut p = k - 1;
        while p > 0 && better(x, top[p - 1]) {
            top[p] = top[p - 1];
            p -= 1;
        }
        top[p] = x;
    }
    if n <= B * k {
        for (j, &x) in v.iter().enumerate() {
            insert(&mut top, (x, j as i32));
        }
        return top;
    }
    // 每块 max（块内不找下标：候选阶段再精确挑）
    let nb = n.div_ceil(B);
    let mut bmax: Vec<f32> = Vec::with_capacity(nb);
    for b in 0..nb {
        let s = b * B;
        bmax.push(seg_max(&v[s..(s + B).min(n)]));
    }
    // top-K 块（块 max 降序、块号升序）
    let mut tb: Vec<(f32, usize)> = vec![(f32::MIN, usize::MAX); k];
    for (b, &m) in bmax.iter().enumerate() {
        if m > tb[k - 1].0 || (m == tb[k - 1].0 && b < tb[k - 1].1) {
            let mut p = k - 1;
            while p > 0 && (m > tb[p - 1].0 || (m == tb[p - 1].0 && b < tb[p - 1].1)) {
                tb[p] = tb[p - 1];
                p -= 1;
            }
            tb[p] = (m, b);
        }
    }
    // 候选 = 所有块 max ≥ 第 K 大块 max 的块（含并列）：全局 top-K 必在其中
    let thr = tb[k - 1].0;
    for (b, &m) in bmax.iter().enumerate() {
        if m >= thr && m > f32::MIN {
            let s = b * B;
            let e = (s + B).min(n);
            for j in s..e {
                insert(&mut top, (v[j], j as i32));
            }
        }
    }
    top
}

/// 一段 f32 的最大值（aarch64 用 NEON，16 元素/轮；NaN 按 > 语义忽略）。
#[cfg(target_arch = "aarch64")]
fn seg_max(v: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = v.len();
    unsafe {
        let p = v.as_ptr();
        let mut vm = vdupq_n_f32(f32::MIN);
        let mut i = 0usize;
        while i + 16 <= n {
            let a = vmaxq_f32(vld1q_f32(p.add(i)), vld1q_f32(p.add(i + 4)));
            let b = vmaxq_f32(vld1q_f32(p.add(i + 8)), vld1q_f32(p.add(i + 12)));
            vm = vmaxq_f32(vm, vmaxq_f32(a, b));
            i += 16;
        }
        let mut m = vmaxvq_f32(vm);
        if m.is_nan() {
            let mut mm = f32::MIN;
            for &x in v {
                if x > mm {
                    mm = x;
                }
            }
            return mm;
        }
        while i < n {
            let x = *p.add(i);
            if x > m {
                m = x;
            }
            i += 1;
        }
        m
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn seg_max(v: &[f32]) -> f32 {
    v.iter().fold(f32::MIN, |a, &x| if x > a { x } else { a })
}

/// 一行 logits 的 argmax（并列取最小下标；严格大于才更新，与原逐元素版同解）。
/// aarch64 走 NEON：16 元素/轮的向量 max，再向量找第一个 == max 的位置（rpcmem 上 608 KB/行，必须一遍扫完）。
#[cfg(target_arch = "aarch64")]
pub fn argmax(v: &[f32]) -> usize {
    use std::arch::aarch64::*;
    let n = v.len();
    if n == 0 {
        return 0;
    }
    unsafe {
        let p = v.as_ptr();
        let mut vmax = vdupq_n_f32(f32::MIN);
        let mut i = 0usize;
        while i + 16 <= n {
            let a = vld1q_f32(p.add(i));
            let b = vld1q_f32(p.add(i + 4));
            let c = vld1q_f32(p.add(i + 8));
            let d = vld1q_f32(p.add(i + 12));
            vmax = vmaxq_f32(vmax, vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d)));
            i += 16;
        }
        let mut m = vmaxvq_f32(vmax);
        while i < n {
            let x = *p.add(i);
            if x > m {
                m = x;
            }
            i += 1;
        }
        if m.is_nan() {
            // NaN 不参与比较（与 > 语义一致）：退回标量
            let mut mm = f32::MIN;
            for &x in v {
                if x > mm {
                    mm = x;
                }
            }
            for (j, &x) in v.iter().enumerate() {
                if x == mm {
                    return j;
                }
            }
            return 0;
        }
        let vm = vdupq_n_f32(m);
        let mut j = 0usize;
        while j + 4 <= n {
            let eq = vceqq_f32(vld1q_f32(p.add(j)), vm);
            if vaddvq_u32(eq) != 0 {
                for k in 0..4 {
                    if *p.add(j + k) == m {
                        return j + k;
                    }
                }
            }
            j += 4;
        }
        while j < n {
            if *p.add(j) == m {
                return j;
            }
            j += 1;
        }
        0
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn argmax(v: &[f32]) -> usize {
    // 两趟（151936 长的 logits，投机循环每轮要 8 行）：先无分支求最大值（8 路展开，能向量化），
    // 再找第一个等于它的下标。严格大于 → 与逐元素版同解（并列取最小下标）。
    let mut m = f32::MIN;
    let mut it = v.chunks_exact(8);
    for c in &mut it {
        let a = if c[0] > c[1] { c[0] } else { c[1] };
        let b = if c[2] > c[3] { c[2] } else { c[3] };
        let d = if c[4] > c[5] { c[4] } else { c[5] };
        let e = if c[6] > c[7] { c[6] } else { c[7] };
        let ab = if a > b { a } else { b };
        let de = if d > e { d } else { e };
        let mx = if ab > de { ab } else { de };
        if mx > m {
            m = mx;
        }
    }
    for &x in it.remainder() {
        if x > m {
            m = x;
        }
    }
    if m == f32::MIN {
        return 0;
    }
    let mut i = 0usize;
    let mut it = v.chunks_exact(8);
    for c in &mut it {
        if c[0] == m {
            return i;
        }
        if c[1] == m {
            return i + 1;
        }
        if c[2] == m {
            return i + 2;
        }
        if c[3] == m {
            return i + 3;
        }
        if c[4] == m {
            return i + 4;
        }
        if c[5] == m {
            return i + 5;
        }
        if c[6] == m {
            return i + 6;
        }
        if c[7] == m {
            return i + 7;
        }
        i += 8;
    }
    for (k, &x) in it.remainder().iter().enumerate() {
        if x == m {
            return i + k;
        }
    }
    0
}

pub fn half_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            m2 &= 0x3ff;
            (s << 31) | ((e2 as u32) << 23) | (m2 << 13)
        }
    } else if e == 31 {
        (s << 31) | 0x7f80_0000 | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

// ---------------------------------------------------------------------------
// dflash2 draft：独立 buffer（w / c / io / draft KV），共享 target 的 `output.weight` 当 head。

/// draft 的 conv base 是 [2048, 2(tap), 2(side)] f32：host 预扩成 4 张 [16, 128, m]（组内广播到 2048 通道，
/// 免掉图里的一个 REPEAT）。名字 `draft.blk.{il}.{kind}_conv_base_s{side}t{tap}`。
pub fn expand_conv_bases(ws: &mut graph::WeightSet, draft: &str) {
    let g = Gguf::open(draft);
    let m = graph::D_BLK as usize;
    for il in 0..graph::D_LAYERS {
        for kind in ["attn", "ffn"] {
            let name = format!("blk.{il}.{kind}_conv_base");
            let idx = g.index[&name];
            assert_eq!(g.tensors[idx].ty, GGML_TYPE_F32, "{name} must be f32");
            let raw = g.read_tensor(draft, idx);
            let base: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            for side in 0..2usize {
                for tap in 0..2usize {
                    let mut v = vec![0f32; 16 * 128 * m];
                    for r in 0..m {
                        for grp in 0..128 {
                            for i in 0..16 {
                                v[i + 16 * grp + 2048 * r] = base[(i + 16 * grp) + 2048 * tap + 4096 * side];
                            }
                        }
                    }
                    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    ws.add_tensor(&format!("draft.{name}_s{side}t{tap}"), GGML_TYPE_F32, [16, 128, m as u64, 1], &bytes);
                }
            }
        }
    }
}

/// 加载 draft gguf 的权重到 WeightSet（张量名加 `draft.` 前缀；selector 的 prev/succ 表只留 host 侧）。
pub fn add_draft_weights(ws: &mut graph::WeightSet, draft: &str) {
    ws.add_gguf_prefixed(draft, "draft.", |n| n != "selector_predecessor.weight" && n != "selector_successor.weight");
    expand_conv_bases(ws, draft);
}

/// selector 表（`[151936, 256]` Q8_0 原样）里取一行 `id` → 256 个 f32。
fn sel_row(tab: &[u8], id: usize) -> Vec<f32> {
    let rb = SEL_RANK / 32 * 34;
    let s = &tab[id * rb..(id + 1) * rb];
    let mut out = vec![0f32; SEL_RANK];
    for b in 0..SEL_RANK / 32 {
        let sc = half_to_f32(u16::from_le_bytes([s[b * 34], s[b * 34 + 1]]));
        for j in 0..32 {
            out[b * 32 + j] = s[b * 34 + 2 + j] as i8 as f32 * sc;
        }
    }
    out
}

pub struct DraftDev {
    pub w: Buffer,
    pub c: Buffer,
    pub io: Buffer,
    pub kv: Buffer,
    inj: HashMap<u32, (DraftGraph, Batch)>, // m = 8 / 64 → inject 图
    mains: HashMap<u32, (DraftGraph, Batch)>, // n_kv = 256/512/1024 → main 图
    embd: TokenEmbd,                          // target 的 token_embd（draft 共享）
    pub compute_bytes: u64,
    sel_prev: Vec<u8>,                        // selector_predecessor [256, 151936] Q8_0 原样
    sel_next: Vec<u8>,                        // selector_successor    [256, 151936] Q8_0 原样
    logits_buf: Vec<f32>,
}

impl DraftDev {
    /// `tw` = target 的权重 buffer（只为共享 head 的 `output.weight`）。
    pub fn new(sess: &mut Session, draft: &str, target_llm: &str, tw: &Buffer) -> DraftDev {
        let mut ws = graph::WeightSet::new();
        // selector_hidden 进 device（gate 的 MUL_MAT）；predecessor/successor 两张 41 MB 表 host 侧走格子用。
        add_draft_weights(&mut ws, draft);
        let mut hws = graph::WeightSet::new();
        hws.add_one(target_llm, "output.weight");
        let kp = KpTable::new();
        let mut injs = HashMap::new();
        let mut compute_bytes = 0u64;
        for m in [graph::D_INJ_M8, graph::D_INJ_M] {
            let g = graph::build_draft_inject(&ws, &kp, m);
            g.built.require_kp();
            compute_bytes = compute_bytes.max(g.built.compute_bytes);
            injs.insert(m, g);
        }
        let mut mains = HashMap::new();
        for n_kv in DEC_NKV {
            let g = graph::build_draft_main(&ws, &hws, &kp, n_kv);
            g.built.require_kp();
            compute_bytes = compute_bytes.max(g.built.compute_bytes);
            mains.insert(n_kv, g);
        }
        let mut w = Buffer::new(&sess.drv, sess.domain_id, ws.data.len(), true).expect("alloc draft weights");
        w.as_mut_slice()[..ws.data.len()].copy_from_slice(&ws.data);
        let mut c = Buffer::new(&sess.drv, sess.domain_id, compute_bytes as usize + 4096, true).expect("alloc draft compute");
        c.as_mut_slice().fill(0);
        let io_bytes = graph::D_IO_BYTES + if std::env::var("QAS_DRAFT_DBG").is_ok() { graph::D_DBG_BYTES } else { 0 };
        let mut io = Buffer::new(&sess.drv, sess.domain_id, io_bytes as usize, true).expect("alloc draft io");
        io.as_mut_slice().fill(0);
        let kv_bytes = (graph::D_KV_LAYER_BYTES * 2 * graph::D_LAYERS as u64) as usize;
        let mut kv = Buffer::new(&sess.drv, sess.domain_id, kv_bytes, true).expect("alloc draft kv");
        kv.as_mut_slice().fill(0);
        let bases: Vec<(u8, (u64, u64, u32))> = vec![
            (graph::BUF_W, (w.base as u64, w.size as u64, w.fd as u32)),
            (graph::BUF_DWT, (tw.base as u64, tw.size as u64, tw.fd as u32)),
            (graph::BUF_C, (c.base as u64, c.size as u64, c.fd as u32)),
            (graph::BUF_IO, (io.base as u64, io.size as u64, io.fd as u32)),
            (graph::BUF_KV, (kv.base as u64, kv.size as u64, kv.fd as u32)),
        ];
        let mut injs2 = HashMap::new();
        for (m, g) in injs {
            let b = Batch::new_mapped(&g.built, &bases);
            injs2.insert(m, (g, b));
        }
        let mut mains2 = HashMap::new();
        for (n_kv, g) in mains {
            let b = Batch::new_mapped(&g.built, &bases);
            mains2.insert(n_kv, (g, b));
        }
        let g = Gguf::open(draft);
        let rd = |name: &str| {
            let i = g.index[name];
            g.read_tensor(draft, i)
        };
        let sel_prev = rd("selector_predecessor.weight");
        let sel_next = rd("selector_successor.weight");
        ws.data = Vec::new();
        DraftDev {
            w,
            c,
            io,
            kv,
            inj: injs2,
            mains: mains2,
            embd: TokenEmbd::open(target_llm),
            compute_bytes,
            sel_prev,
            sel_next,
            logits_buf: Vec::new(),
        }
    }

    pub fn info(&self) -> String {
        format!(
            "draft: w {} MiB, compute {} KiB, io {} KiB, kv {} MiB",
            self.w.size / (1024 * 1024),
            self.compute_bytes / 1024,
            graph::D_IO_BYTES / 1024,
            self.kv.size / (1024 * 1024)
        )
    }

    /// 把 3 路 target tap（每路 [rows, 2048] 行主序，行 i = 位置 pos0+i）灌进 draft KV。
    /// tap 顺序 = `graph::LLM_TAP_LAYERS`（draft gguf 的 `dflash.target_layers`）；按 D_INJ_M 分块。
    pub fn inject(&mut self, sess: &mut Session, taps: &[Vec<f32>], rows: usize, pos0: u32) {
        let ib = graph::D_IO_INP as usize;
        let po = graph::D_IO_POS as usize;
        let ko = graph::D_IO_KIDX as usize;
        let vo = graph::D_IO_VIDX as usize;
        let mut done = 0;
        while done < rows {
            let rem = rows - done;
            // 尾部 ≤8 行走小桶图（投机轮全是这一档）；否则按 64 行整块
            let m = if rem <= graph::D_INJ_M8 as usize { graph::D_INJ_M8 as usize } else { graph::D_INJ_M as usize };
            let n = rem.min(m);
            let io = self.io.as_mut_slice();
            io[ib..ib + m * 6144 * 4].fill(0);
            for i in 0..n {
                for k in 0..3 {
                    let s = &taps[k][(done + i) * 2048..(done + i + 1) * 2048];
                    let d = ib + (i * 6144 + k * 2048) * 4;
                    let sb = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, 8192) };
                    io[d..d + 8192].copy_from_slice(sb);
                }
            }
            for i in 0..m {
                // pad 行的 KV 索引指向垃圾槽（D_CTX），不会污染真实位置
                let slot: i64 = if i < n { pos0 as i64 + (done + i) as i64 } else { graph::D_CTX as i64 };
                let p: i32 = if i < n { (pos0 + (done + i) as u32) as i32 } else { 0 };
                io[po + i * 4..po + i * 4 + 4].copy_from_slice(&p.to_le_bytes());
                io[ko + i * 8..ko + i * 8 + 8].copy_from_slice(&slot.to_le_bytes());
                io[vo + i * 8..vo + i * 8 + 8].copy_from_slice(&slot.to_le_bytes());
            }
            self.inj[&(m as u32)].1.run(sess);
            done += n;
        }
    }

    /// 一次 draft block 前向：`tokens` = [id_last, mask×7]，位置 pos0..pos0+7 → 8 组 logits
    /// （行 i 的 logits 预测位置 pos0+i 的 token；行 0 是已知的 id_last）。
    pub fn block(&mut self, sess: &mut Session, tokens: &[i32], pos0: u32) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let m = graph::D_BLK as usize;
        self.block_run(sess, tokens, pos0);
        let io = self.io.as_slice();
        let rows = |off: usize, w: usize| -> Vec<Vec<f32>> {
            (0..m).map(|i| f32_block(&io[off + i * w * 4..][..w * 4]).to_vec()).collect()
        };
        (rows(graph::D_IO_LOGITS as usize, graph::D_VOCAB as usize), rows(graph::D_IO_GATE as usize, 256))
    }

    /// block 但只在 IO 区上求每行 top-16（投机循环要的就是这个，不必拷 8×608 KB 的 logits）。
    pub fn block_top(&mut self, sess: &mut Session, tokens: &[i32], pos0: u32) -> (Vec<Vec<(f32, i32)>>, Vec<Vec<f32>>) {
        let m = graph::D_BLK as usize;
        let dbg = std::env::var("QAS_TIME").is_ok();
        let t0 = std::time::Instant::now();
        self.block_run(sess, tokens, pos0);
        let t_run = t0.elapsed().as_secs_f64() * 1e3;
        let w = graph::D_VOCAB as usize;
        let t1 = std::time::Instant::now();
        // 一次 memcpy 拉进本地再求 top-K（rpcmem 上逐元素扫 608 KB 慢）。
        // row 0 是 anchor 自己的 logits（谁都不看）→ 只搬 row 1..m，top[0] 留空占位。
        self.logits_buf.clear();
        let lo = graph::D_IO_LOGITS as usize + w * 4;
        self.logits_buf.extend_from_slice(f32_block(&self.io.as_slice()[lo..][..(m - 1) * w * 4]));
        let t_copy = t1.elapsed().as_secs_f64() * 1e3;
        let t2 = std::time::Instant::now();
        let top: Vec<Vec<(f32, i32)>> =
            std::iter::once(Vec::new()).chain(self.logits_buf.chunks_exact(w).map(|r| top_k(r, SEL_K))).collect();
        let go = graph::D_IO_GATE as usize;
        let gate = (0..m).map(|i| f32_block(&self.io.as_slice()[go + i * 256 * 4..][..256 * 4]).to_vec()).collect();
        if dbg {
            crate::elog!(
                "  [time] draft run {t_run:.2} copy {t_copy:.2} topk {:.2} ms",
                t2.elapsed().as_secs_f64() * 1e3
            );
        }
        (top, gate)
    }

    fn block_run(&mut self, sess: &mut Session, tokens: &[i32], pos0: u32) {
        let m = graph::D_BLK as usize;
        assert!(tokens.len() == m, "draft main 要 {m} 个 token");
        assert!(pos0 + m as u32 <= graph::D_CTX, "draft ctx full (pos0 {pos0})");
        let n_kv = nkv_bucket((pos0 + m as u32).div_ceil(256) * 256);
        let mut eb_bytes = vec![0u8; m * 8192];
        let mut qrow = vec![0u8; self.embd.row_bytes];
        for i in 0..m {
            self.embd.read_row(tokens[i], &mut qrow);
            self.embd.dequant_row(&qrow, &mut eb_bytes[i * 8192..(i + 1) * 8192]);
        }
        let io = self.io.as_mut_slice();
        let eb = graph::D_IO_EMBD as usize;
        io[eb..eb + m * 8192].copy_from_slice(&eb_bytes);
        let mo = graph::D_IO_MASK as usize;
        for i in 0..m {
            for j in 0..n_kv as usize {
                let v: u16 = if j <= pos0 as usize + m - 1 { 0 } else { 0xfc00 };
                let o = mo + (i * n_kv as usize + j) * 2;
                io[o..o + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        let po = graph::D_IO_POS as usize;
        let ko = graph::D_IO_KIDX as usize;
        let vo = graph::D_IO_VIDX as usize;
        for i in 0..m {
            let p = pos0 + i as u32;
            io[po + i * 4..po + i * 4 + 4].copy_from_slice(&(p as i32).to_le_bytes());
            io[ko + i * 8..ko + i * 8 + 8].copy_from_slice(&(p as i64).to_le_bytes());
            io[vo + i * 8..vo + i * 8 + 8].copy_from_slice(&(p as i64).to_le_bytes());
        }
        self.mains[&n_kv].1.run(sess);
    }

    /// dflash2 selector 的贪心格子行走（对照 llama.cpp `common_speculative_impl_draft_dflash2::draft`）：
    /// 每个位置 i（1..8）在 top-K 候选上打分 `unary[k] + successor[cand_k]·(predecessor[prev] * gate[i])`，
    /// 取 argmax 的候选作为该位置的 draft token，并作为下一位置的 predecessor。
    pub fn selector_walk(&self, top: &[Vec<(f32, i32)>], gate: &[Vec<f32>], anchor: i32) -> Vec<i32> {
        let m = top.len();
        let mut out = Vec::with_capacity(m - 1);
        let mut prev = anchor;
        for i in 1..m {
            let sc = self.pos_scores(&top[i], &gate[i], prev);
            let mut best = (f32::MIN, 0usize);
            for (k, &(_, u, dot)) in sc.iter().enumerate() {
                let v = u + dot;
                if v > best.0 {
                    best = (v, k);
                }
            }
            prev = sc[best.1].0;
            out.push(prev);
        }
        out
    }

    /// 一个位置的候选打分：`(id, unary, dot)`，dot = successor[id]·(predecessor[prev] * gate)。
    fn pos_scores(&self, t: &[(f32, i32)], gate_i: &[f32], prev_id: i32) -> Vec<(i32, f32, f32)> {
        let p = sel_row(&self.sel_prev, prev_id as usize);
        let cond: Vec<f32> = (0..SEL_RANK).map(|r| p[r] * gate_i[r]).collect();
        t.iter()
            .map(|&(u, id)| {
                let s = sel_row(&self.sel_next, id as usize);
                let mut dot = 0f32;
                for r in 0..SEL_RANK {
                    dot += s[r] * cond[r];
                }
                (id, u, dot)
            })
            .collect()
    }

    /// 诊断（`QAS_SEL_DBG`）：每个位置的候选打分，`chosen` = 本次实际选出的 draft token。
    pub fn selector_scores(&self, top: &[Vec<(f32, i32)>], gate: &[Vec<f32>], anchor: i32, chosen: &[i32]) -> Vec<Vec<(i32, f32, f32)>> {
        (1..top.len())
            .map(|i| self.pos_scores(&top[i], &gate[i], if i == 1 { anchor } else { chosen[i - 2] }))
            .collect()
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// 逐元素参考：严格大于才更新 → 并列取最小下标，NaN 忽略（与 `if x > m` 语义一致）。
    fn argmax_ref(v: &[f32]) -> usize {
        let mut m = f32::MIN;
        let mut bi = 0usize;
        for (i, &x) in v.iter().enumerate() {
            if x > m {
                m = x;
                bi = i;
            }
        }
        bi
    }

    fn top_k_ref(v: &[f32], k: usize) -> Vec<(f32, i32)> {
        let mut all: Vec<(f32, i32)> = v.iter().enumerate().map(|(i, &x)| (x, i as i32)).collect();
        all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
        all.truncate(k);
        while all.len() < k {
            all.push((f32::MIN, i32::MAX));
        }
        all
    }

    #[test]
    fn argmax_matches_scalar_on_edges() {
        let mut cases: Vec<Vec<f32>> = Vec::new();
        cases.push(vec![]);
        cases.push(vec![1.0]);
        cases.push(vec![f32::MIN; 7]);
        cases.push(vec![f32::NEG_INFINITY; 9]);
        cases.push(vec![f32::NAN, 1.0, 2.0, f32::NAN, 2.0]);
        cases.push(vec![f32::NAN; 5]);
        // 长度 1..64 的抖动数组（含大量并列、边界值）
        let mut seed = 0x1234_5678u32;
        for n in 1..=64usize {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                v.push(((seed >> 20) % 7) as f32 - 3.0);
            }
            cases.push(v);
        }
        // 大数组（走 4 lane 主体 + 尾巴）
        for n in [1023usize, 1024, 1025, 151936] {
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                v.push(((seed >> 16) % 1000) as f32 * 0.01 + (i == 777) as i32 as f32);
            }
            cases.push(v);
        }
        for (ci, v) in cases.iter().enumerate() {
            assert_eq!(argmax(v), argmax_ref(v), "case {ci} len {}", v.len());
        }
    }

    #[test]
    fn top_k_matches_ref() {
        let mut seed = 0x9e37_79b9u32;
        for n in [1usize, 63, 64, 65, 1024, 1025, 151936] {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                // 粗量化 → 大量并列值，压 tie 规则
                v.push(((seed >> 20) % 40) as f32 * 0.25);
            }
            if n > 5 {
                v[n - 1] = 100.0;
                v[n / 2] = 100.0;
            }
            let got = top_k(&v, SEL_K);
            let want = top_k_ref(&v, SEL_K);
            assert_eq!(got, want, "n {n}");
        }
        // 全等数组（极端 tie）
        let v = vec![0.5f32; 4096];
        assert_eq!(top_k(&v, SEL_K), top_k_ref(&v, SEL_K));
    }
}
