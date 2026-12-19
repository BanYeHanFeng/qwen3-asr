//! 静态图构造器：张量描述符 + 静态 buffer offset + kparams 查表。
//! A 路线 dump 给出每个 op 的 (opcode, params, 张量描述符)，这是唯一真值来源；
//! 这里按同样的形状/类型/步长重建 op 列表，kparams 用形状 hash 查表。

use crate::gguf::*;
use crate::htp::*;
use crate::kparams::{key_hash, key_tensor, KeyTensor, KpTable};
use crate::session::{Buffer, Session};
use crate::tile;
use std::collections::HashMap;

pub const BUF_W: u8 = 0;
pub const BUF_C: u8 = 1;
pub const BUF_IO: u8 = 2;
pub const BUF_KV: u8 = 3;

#[derive(Clone, Copy, Debug)]
pub struct T {
    pub ty: u32,
    pub flags: u32,
    pub ne: [u32; 4],
    pub nb: [u32; 4],
    pub buf: u8,
    pub off: u64,
}

/// HTP 侧的 (每块元素数, 每块字节数)；注意 ty 是 htp_data_type 编号，不是 ggml_type。
fn htp_block(ty: u32) -> (u64, u64) {
    match ty {
        HTP_TYPE_F32 => (1, 4),
        HTP_TYPE_F16 | HTP_TYPE_BF16 => (1, 2),
        HTP_TYPE_Q8_0 => (32, 34),
        HTP_TYPE_Q4_0 => (32, 18),
        HTP_TYPE_Q4_K => (256, 144),
        HTP_TYPE_Q5_K => (256, 176),
        HTP_TYPE_IQ4_NL => (32, 18),
        HTP_TYPE_IQ4_XS => (256, 136),
        HTP_TYPE_I32 => (1, 4),
        HTP_TYPE_I64 => (1, 8),
        _ => panic!("unsupported htp type {ty}"),
    }
}

/// ggml 口径的 nb[0]：量化类型是块字节数（Q8_0 → 34、IQ4_XS → 136），普通类型是元素字节数。
fn type_size(ty: u32) -> u64 {
    htp_block(ty).1
}

pub fn htp_row_bytes(ty: u32, ne0: u32) -> u64 {
    let (be, bb) = htp_block(ty);
    (ne0 as u64).div_ceil(be) * bb
}

pub fn tensor_bytes(t: &T) -> u64 {
    let mut sz = htp_row_bytes(t.ty, t.ne[0]);
    for i in 1..4 {
        sz += (t.ne[i] as u64 - 1) * t.nb[i] as u64;
    }
    sz
}

fn contig_nb(ty: u32, ne: [u32; 4]) -> [u32; 4] {
    let mut nb = [0u32; 4];
    nb[0] = type_size(ty) as u32;
    nb[1] = htp_row_bytes(ty, ne[0]) as u32;
    nb[2] = nb[1] * ne[1];
    nb[3] = nb[2] * ne[2];
    nb
}

/// 权重集合：一个平面 buffer（BUF_W），张量按 S11 的 tiled/raw 规则摆放。
pub struct WeightSet {
    pub data: Vec<u8>,
    pub map: HashMap<String, T>,
    pub off2name: HashMap<u64, String>,
}

impl WeightSet {
    pub fn new() -> WeightSet {
        WeightSet { data: Vec::new(), map: HashMap::new(), off2name: HashMap::new() }
    }

    /// 读入一个 gguf 的全部张量（可多次调用，追加）。
    pub fn add_gguf(&mut self, path: &str) {
        let g = Gguf::open(path);
        for (i, ti) in g.tensors.iter().enumerate() {
            let raw = g.read_tensor(path, i);
            self.add_tensor(&ti.name, ti.ty, ti.ne, &raw);
        }
    }

    /// 只加载 keep(name) 为真的张量，名字加 `prefix`（draft gguf 用：与 target 的张量名错开）。
    pub fn add_gguf_prefixed(&mut self, path: &str, prefix: &str, keep: impl Fn(&str) -> bool) {
        let g = Gguf::open(path);
        for (i, ti) in g.tensors.iter().enumerate() {
            if !keep(&ti.name) {
                continue;
            }
            let raw = g.read_tensor(path, i);
            self.add_tensor(&format!("{prefix}{}", ti.name), ti.ty, ti.ne, &raw);
        }
    }

    /// 只加载一个张量（不打前缀）。
    pub fn add_one(&mut self, path: &str, name: &str) {
        let g = Gguf::open(path);
        let i = g.index[name];
        let raw = g.read_tensor(path, i);
        let ti = &g.tensors[i];
        self.add_tensor(name, ti.ty, ti.ne, &raw);
    }

    /// A 路线只 tile MUL_MAT 的权重（view/gather 用的张量保持原样 F32）。
    fn never_tiled(name: &str) -> bool {
        name.ends_with("position_embd.weight") || name.ends_with("token_embd.weight") || name.ends_with("conv_base")
    }

    pub fn add_tensor(&mut self, name: &str, ty: u32, ne: [u64; 4], raw: &[u8]) {
        while self.data.len() % 64 != 0 {
            self.data.push(0);
        }
        let off = self.data.len() as u64;
        let (htp_ty, htp_flags, hne, hnb) = if tile::is_tiled_weight_tensor(ty, ne) && !Self::never_tiled(name) {
            let tl = tile::tile_weight(ty, ne, raw);
            self.data.extend_from_slice(&tl.data);
            let ne0p = (ne[0] as u32).div_ceil(32) * 32;
            let ne1p = (ne[1] as u32).div_ceil(32) * 32;
            let ne_h = [ne0p, ne1p, ne[2] as u32, ne[3] as u32];
            let nb = [type_size(tl.htp_type) as u32, tl.nb[1], tl.nb[2], tl.nb[3]];
            (tl.htp_type, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED, ne_h, nb)
        } else {
            let hne = [ne[0] as u32, ne[1] as u32, ne[2] as u32, ne[3] as u32];
            let nb = contig_nb(ty, hne);
            self.data.extend_from_slice(raw);
            // token_embd 在 A 里是 flags 0（不是 WEIGHT，但照样在 device 侧做 GET_ROWS）
            let flags = if name.ends_with("token_embd.weight") { 0 } else { HTP_TENSOR_WEIGHT };
            (ty, flags, hne, nb)
        };
        let t = T { ty: htp_ty, flags: htp_flags, ne: hne, nb: hnb, buf: BUF_W, off };
        self.off2name.insert(off, name.to_string());
        self.map.insert(name.to_string(), t);
    }

    pub fn get(&self, name: &str) -> T {
        *self.map.get(name).unwrap_or_else(|| panic!("weight tensor {name} not loaded"))
    }
}

pub struct RawOp {
    pub opcode: u32,
    pub params: [i32; HTP_OP_MAX_PARAMS],
    pub src: Vec<u16>,
    pub dst: Vec<u16>,
}

pub struct Builder {
    pub ts: Vec<T>,
    view: Vec<Option<(u16, u64)>>,
    pub ops: Vec<RawOp>,
    pub no_reuse: bool,
}

impl Builder {
    pub fn new() -> Builder {
        Builder { ts: Vec::new(), view: Vec::new(), ops: Vec::new(), no_reuse: std::env::var("S12_NO_REUSE").is_ok() }
    }

    fn push(&mut self, t: T, v: Option<(u16, u64)>) -> u16 {
        assert!(self.ts.len() < u16::MAX as usize, "too many tensors");
        self.ts.push(t);
        self.view.push(v);
        (self.ts.len() - 1) as u16
    }

    pub fn t(&mut self, ty: u32, ne: [u32; 4], buf: u8) -> u16 {
        let nb = contig_nb(ty, ne);
        self.push(T { ty, flags: 0, ne, nb, buf, off: 0 }, None)
    }

    /// 指定 buffer 内固定偏移（IO 区的输入/输出）。
    pub fn t_at(&mut self, ty: u32, ne: [u32; 4], buf: u8, off: u64) -> u16 {
        let nb = contig_nb(ty, ne);
        self.push(T { ty, flags: 0, ne, nb, buf, off }, None)
    }

    /// base 上的视图（同 buffer，offset 相对 base；flags 显式给，A 的 view 一律 0）。
    pub fn view(&mut self, base: u16, ty: u32, flags: u32, ne: [u32; 4], nb: [u32; 4], off: u64) -> u16 {
        let b = self.ts[base as usize];
        self.push(T { ty, flags, ne, nb, buf: b.buf, off: 0 }, Some((base, off)))
    }

    pub fn push_w(&mut self, t: T) -> u16 {
        self.push(t, None)
    }

    pub fn w(&mut self, ws: &WeightSet, name: &str) -> u16 {
        let t = ws.get(name);
        self.push(t, None)
    }

    /// 权重张量的无权重标志视图（A 里 position_embd 的 view 就是 fl0）。
    pub fn wview(&mut self, ws: &WeightSet, name: &str, ne: [u32; 4], nb: [u32; 4], off: u64) -> u16 {
        let base = self.w(ws, name);
        let t = self.ts[base as usize];
        self.push(T { ty: t.ty, flags: 0, ne, nb, buf: t.buf, off: 0 }, Some((base, off)))
    }

    pub fn op(&mut self, opcode: u32, params: &[i32], src: &[u16], dst: &[u16]) {
        let mut p = [0i32; HTP_OP_MAX_PARAMS];
        for (i, &v) in params.iter().enumerate() {
            p[i] = v;
        }
        self.ops.push(RawOp { opcode, params: p, src: src.to_vec(), dst: dst.to_vec() });
    }

    pub fn op0(&mut self, opcode: u32, src: &[u16], dst: &[u16]) {
        self.op(opcode, &[], src, dst);
    }

    /// 定偏移 + 查 kparams。
    pub fn finish(mut self, kp: &KpTable) -> Built {
        // 1. 计算 buffer 静态布局（只对 BUF_C 的非 view 张量；view 跟随 base）
        let mut birth = vec![usize::MAX; self.ts.len()];
        let mut death = vec![0usize; self.ts.len()];
        for (oi, op) in self.ops.iter().enumerate() {
            for &t in op.src.iter().chain(op.dst.iter()) {
                let t = t as usize;
                birth[t] = birth[t].min(oi);
                death[t] = death[t].max(oi);
            }
        }
        // view 的活跃区间并回 base（view 排在 base 之后，逆序一遍即可）
        for i in (0..self.ts.len()).rev() {
            if let Some((base, _)) = self.view[i] {
                let b = base as usize;
                birth[b] = birth[b].min(birth[i]);
                death[b] = death[b].max(death[i]);
            }
        }
        let mut compute_bytes = 0u64;
        {
            let mut idx: Vec<usize> = (0..self.ts.len())
                .filter(|&i| self.view[i].is_none() && self.ts[i].buf == BUF_C)
                .collect();
            idx.sort_by_key(|&i| (birth[i], i));
            let mut free: Vec<(u64, u64)> = Vec::new();
            let mut live: Vec<(usize, u64, u64)> = Vec::new();
            for i in idx {
                if birth[i] == usize::MAX {
                    continue;
                }
                live.retain(|&(d, off, sz)| {
                    if d < birth[i] && !self.no_reuse {
                        free.push((off, sz));
                        free.sort();
                        false
                    } else {
                        true
                    }
                });
                let need = tensor_bytes(&self.ts[i]).div_ceil(64) * 64;
                let mut placed = None;
                for (fi, &(off, fsz)) in free.iter().enumerate() {
                    if fsz >= need {
                        placed = Some((off, fsz));
                        free.remove(fi);
                        break;
                    }
                }
                let off = match placed {
                    Some((off, fsz)) => {
                        if fsz > need {
                            free.push((off + need, fsz - need));
                            free.sort();
                        }
                        off
                    }
                    None => {
                        let o = compute_bytes;
                        compute_bytes = o + need;
                        o
                    }
                };
                self.ts[i].off = off;
                live.push((death[i], off, need));
            }
        }

        // 2. 解析 view 偏移（创建序 = base 先于 view）
        for i in 0..self.ts.len() {
            if let Some((base, o)) = self.view[i] {
                let b = self.ts[base as usize];
                self.ts[i].off = b.off + o;
                self.ts[i].buf = b.buf;
            }
        }

        // 3. 用到的 buffer → 批内下标
        let mut bufs: Vec<u8> = Vec::new();
        for t in &self.ts {
            if !bufs.contains(&t.buf) {
                bufs.push(t.buf);
            }
        }
        for t in self.ts.iter_mut() {
            t.buf = bufs.iter().position(|&b| b == t.buf).unwrap() as u8;
        }

        // 4. 查 kparams（缺的表项留给 kp-gen 补，调用方用 require_kp 卡住）
        let mut ops = Vec::with_capacity(self.ops.len());
        let mut missing = Vec::new();
        let desc = |t: T| Desc { ty: t.ty, flags: t.flags, ne: t.ne, nb: t.nb };
        for op in self.ops.iter() {
            let kt = |id: u16| -> KeyTensor {
                let t = self.ts[id as usize];
                key_tensor(t.ty, t.flags, t.ne)
            };
            let src: Vec<KeyTensor> = op.src.iter().map(|&s| kt(s)).collect();
            let dst: Vec<KeyTensor> = op.dst.iter().map(|&d| kt(d)).collect();
            let h = key_hash(op.opcode, &op.params, &src, &dst);
            let kparams = match kp.get(h) {
                Some(k) => k,
                None => {
                    missing.push(Miss {
                        hash: h,
                        opcode: op.opcode,
                        params: op.params,
                        src: op.src.iter().map(|&s| desc(self.ts[s as usize])).collect(),
                        dst: op.dst.iter().map(|&d| desc(self.ts[d as usize])).collect(),
                    });
                    [0i32; HTP_OP_MAX_KERN_PARAMS]
                }
            };
            let mut d = HtpOpDesc { opcode: op.opcode, params: op.params, kernel_params: kparams, ..Default::default() };
            for (i, &s) in op.src.iter().enumerate() {
                d.src[i] = s;
            }
            for (i, &s) in op.dst.iter().enumerate() {
                d.dst[i] = s;
            }
            ops.push(d);
        }

        Built { tensors: self.ts, ops, bufs, compute_bytes, missing }
    }
}

/// 张量描述符（kp-gen 的请求里一起带上 nb：hash 不含步长，求解要看）
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Desc {
    pub ty: u32,
    pub flags: u32,
    pub ne: [u32; 4],
    pub nb: [u32; 4],
}

pub struct Miss {
    pub hash: u64,
    pub opcode: u32,
    pub params: [i32; HTP_OP_MAX_PARAMS],
    pub src: Vec<Desc>,
    pub dst: Vec<Desc>,
}

pub struct Built {
    pub tensors: Vec<T>,
    pub ops: Vec<HtpOpDesc>,
    pub bufs: Vec<u8>, // 批内下标 → BUF_* id
    pub compute_bytes: u64,
    pub missing: Vec<Miss>,
}

impl Built {
    pub fn require_kp(&self) {
        let Some(m) = self.missing.first() else { return };
        let mut s = format!("kparams miss: hash {:016x} opcode {} params {:?} src [", m.hash, m.opcode, &m.params[..6]);
        for d in &m.src {
            s += &format!(" ty{} fl{} ne{:?}", d.ty, d.flags, d.ne);
        }
        s += " ] dst [";
        for d in &m.dst {
            s += &format!(" ty{} fl{} ne{:?}", d.ty, d.flags, d.ne);
        }
        s += " ]";
        panic!("{s}");
    }

    /// 把 bufs/tensors/ops 写进消息区 slot 0；bufs 按 self.bufs 顺序给出 (base, size)。
    pub fn encode_msg(&self, buf_bases: &[(u64, u64, u32)], msg: &mut [u8]) -> (u32, u32, u32, usize) {
        let nb = self.bufs.len();
        let nt = self.tensors.len();
        let no = self.ops.len();
        let msg_len = 24 * nb + 56 * nt + 232 * no;
        assert!(msg_len <= msg.len(), "op batch message too big: {msg_len} > {}", msg.len());
        for (i, &b) in self.bufs.iter().enumerate() {
            let (base, size, fd) = buf_bases[b as usize];
            let bust = HtpBufDesc { base, size, flags: 0, fd };
            msg[i * 24..i * 24 + 24].copy_from_slice(unsafe {
                std::slice::from_raw_parts(&bust as *const HtpBufDesc as *const u8, 24)
            });
        }
        let t_off = 24 * nb;
        for (i, t) in self.tensors.iter().enumerate() {
            let ht = HtpTensor {
                data: t.off,
                size: tensor_bytes(t) as u32,
                flags: t.flags,
                ty: t.ty,
                bi: t.buf as u16,
                ti: i as u16,
                ne: t.ne,
                nb: t.nb,
            };
            msg[t_off + i * 56..t_off + i * 56 + 56].copy_from_slice(unsafe {
                std::slice::from_raw_parts(&ht as *const HtpTensor as *const u8, 56)
            });
        }
        let o_off = 24 * nb + 56 * nt;
        for (i, o) in self.ops.iter().enumerate() {
            msg[o_off + i * 232..o_off + i * 232 + 232].copy_from_slice(unsafe {
                std::slice::from_raw_parts(o as *const HtpOpDesc as *const u8, 232)
            });
        }
        (nb as u32, nt as u32, no as u32, msg_len)
    }
}

/// 已编码好的 op batch（设备 buffer 指针不变时 msg 内容恒定，可反复提交）。
pub struct Batch {
    msg: Vec<u8>,
    nb: u32,
    nt: u32,
    no: u32,
}

impl Batch {
    /// `bufs` 按 BUF_* 下标对齐（乱序的 KV buffer 位置给 null 占位）。
    pub fn new(built: &Built, bufs: &[&Buffer]) -> Batch {
        let bases: Vec<(u64, u64, u32)> = bufs.iter().map(|b| (b.base as u64, b.size as u64, b.fd as u32)).collect();
        Batch::from_bases(built, &bases)
    }

    /// 按原始 BUF_* id 映射的 bases（draft 图用：权重 buffer 分 draft / target 两个）。
    /// 注意 encode_msg 用原始 id 下标取 bases，所以这里也按 id 排。
    pub fn new_mapped(built: &Built, bufs: &[(u8, (u64, u64, u32))]) -> Batch {
        let n = bufs.iter().map(|(i, _)| *i as usize + 1).max().unwrap_or(1);
        let mut bases = vec![(0u64, 0u64, 0u32); n];
        for &(id, b) in bufs {
            bases[id as usize] = b;
        }
        for &id in &built.bufs {
            assert!(bufs.iter().any(|(i, _)| *i == id), "no buffer for id {id}");
        }
        Batch::from_bases(built, &bases)
    }

    fn from_bases(built: &Built, bases: &[(u64, u64, u32)]) -> Batch {
        // QAS_OPS=1,7,9：只提交这些 op（诊断用，配 QAS_TRACE 抓事件环）
        let sel: Option<Vec<usize>> = std::env::var("QAS_OPS").ok().map(|v| {
            v.split(',').filter_map(|s| s.trim().parse::<usize>().ok()).collect()
        });
        let mut built = Built { tensors: built.tensors.clone(), ops: built.ops.clone(), bufs: built.bufs.clone(), compute_bytes: built.compute_bytes, missing: vec![] };
        if let Some(sel) = sel {
            built.ops = sel.iter().filter_map(|&i| built.ops.get(i).cloned()).collect();
        }
        let mut msg = vec![0u8; 56 * built.tensors.len() + 232 * built.ops.len() + 24 * 64];
        let (nb, nt, no, len) = built.encode_msg(&bases, &mut msg);
        msg.truncate(len);
        Batch { msg, nb, nt, no }
    }

    pub fn run(&self, sess: &mut Session) -> HtpOpBatchRsp {
        let off = sess.ring_off();
        sess.msg.as_mut_slice()[off..off + self.msg.len()].copy_from_slice(&self.msg);
        sess.submit(off, self.msg.len(), self.nb, self.nt, self.no).expect("submit")
    }
}

// ---------------------------------------------------------------------------
// encoder 图：mel f32 [800,128] → projected f32 [2048,104]（24 层 ViT，A 的 482 op 结构 + FA mask）

pub const ENC_EMBD: u32 = 1024;
pub const ENC_FFN: u32 = 4096;
pub const ENC_HEAD: u32 = 16;
pub const ENC_DK: u32 = 64;
pub const ENC_N_MEL: u32 = 128;
pub const ENC_FRAMES: u32 = 800;
pub const ENC_CHUNK: u32 = 100;
pub const ENC_CHUNKS: u32 = 8;
pub const ENC_TOK: u32 = ENC_CHUNKS * 13;
pub const ENC_POS: u32 = 13;
pub const ENC_LAYERS: u32 = 24;
pub const ENC_PROJ: u32 = 2048;
pub const ENC_MEL_BYTES: u64 = ENC_FRAMES as u64 * ENC_N_MEL as u64 * 4;
pub const ENC_MASK_BYTES: u64 = ENC_TOK as u64 * ENC_TOK as u64 * 2;

pub struct EncoderGraph {
    pub built: Built,
    pub mel: u16,
    pub mask: u16,
    pub out: u16,
    pub proj_off: u64,
}

pub fn build_encoder(ws: &WeightSet, kp: &KpTable) -> EncoderGraph {
    use crate::htp::*;
    let mut b = Builder::new();
    let f32t = HTP_TYPE_F32;
    let f16t = HTP_TYPE_F16;

    let mel = b.t_at(f32t, [ENC_FRAMES, ENC_N_MEL, 1, 1], BUF_IO, 0);
    let mask = b.t_at(f16t, [ENC_TOK, ENC_TOK, 1, 1], BUF_IO, ENC_MEL_BYTES);

    // ---- conv stem
    let t = ENC_TOK / 13; // 8 chunks
    let mel_v = b.view(mel, f32t, 0, [ENC_CHUNK, ENC_N_MEL, 1, t], [4, ENC_FRAMES * 4, ENC_CHUNK * 4, ENC_CHUNK * 4], 0);
    let chunks = b.t(f32t, [ENC_CHUNK, ENC_N_MEL, 1, t], BUF_C);
    b.op0(HTP_OP_CPY, &[mel_v], &[chunks]);

    // bias/GELU 做在 matmul 输出上：行长 25600/6400/1664，比转置后的 W=50/25/13 快 ~8×
    let w1 = b.w(ws, "a.conv2d.1.weight");
    let b1 = b.wview(ws, "a.conv2d.1.bias", [1, 480, 1, 1], [4, 4, 1920, 1920], 0);
    let im1 = b.t(f16t, [9, 50, 64, t], BUF_C);
    b.op(HTP_OP_IM2COL, &[2, 2, 1, 1, 1, 1, 1], &[w1, chunks], &[im1]);
    let im1_v = b.view(im1, f16t, 0, [9, 50 * 64 * t, 1, 1], [2, 18, 460800, 460800], 0);
    let w1_v = b.view(w1, f16t, 0, [9, 480, 1, 1], [2, 18, 8640, 8640], 0);
    let o1 = b.t(f32t, [50 * 64 * t, 480, 1, 1], BUF_C);
    b.op0(HTP_OP_MUL_MAT, &[im1_v, w1_v], &[o1]);
    b.op0(HTP_OP_ADD, &[o1, b1], &[o1]);
    b.op(HTP_OP_UNARY_GELU_ERF, &[16], &[o1], &[o1]);
    let o1_v = b.view(o1, f32t, 0, [50, 64, 480, t], [4, 200, 102400, 12800], 0);
    let h1 = b.t(f32t, [50, 64, 480, t], BUF_C);
    b.op0(HTP_OP_CPY, &[o1_v], &[h1]);

    let w2 = b.w(ws, "a.conv2d.2.weight");
    let b2 = b.wview(ws, "a.conv2d.2.bias", [1, 480, 1, 1], [4, 4, 1920, 1920], 0);
    let im2 = b.t(f16t, [4320, 25, 32, t], BUF_C);
    b.op(HTP_OP_IM2COL, &[2, 2, 1, 1, 1, 1, 1], &[w2, h1], &[im2]);
    let im2_v = b.view(im2, f16t, 0, [4320, 25 * 32 * t, 1, 1], [2, 8640, 55296000, 55296000], 0);
    let w2_v = b.view(w2, f16t, 0, [4320, 480, 1, 1], [2, 8640, 4147200, 4147200], 0);
    let o2 = b.t(f32t, [25 * 32 * t, 480, 1, 1], BUF_C);
    b.op0(HTP_OP_MUL_MAT, &[im2_v, w2_v], &[o2]);
    b.op0(HTP_OP_ADD, &[o2, b2], &[o2]);
    b.op(HTP_OP_UNARY_GELU_ERF, &[16], &[o2], &[o2]);
    let o2_v = b.view(o2, f32t, 0, [25, 32, 480, t], [4, 100, 25600, 3200], 0);
    let h2 = b.t(f32t, [25, 32, 480, t], BUF_C);
    b.op0(HTP_OP_CPY, &[o2_v], &[h2]);

    let w3 = b.w(ws, "a.conv2d.3.weight");
    let b3 = b.wview(ws, "a.conv2d.3.bias", [1, 480, 1, 1], [4, 4, 1920, 1920], 0);
    let im3 = b.t(f16t, [4320, 13, 16, t], BUF_C);
    b.op(HTP_OP_IM2COL, &[2, 2, 1, 1, 1, 1, 1], &[w3, h2], &[im3]);
    let im3_v = b.view(im3, f16t, 0, [4320, 13 * 16 * t, 1, 1], [2, 8640, 14376960, 14376960], 0);
    let w3_v = b.view(w3, f16t, 0, [4320, 480, 1, 1], [2, 8640, 4147200, 4147200], 0);
    let o3 = b.t(f32t, [13 * 16 * t, 480, 1, 1], BUF_C);
    b.op0(HTP_OP_MUL_MAT, &[im3_v, w3_v], &[o3]);
    b.op0(HTP_OP_ADD, &[o3, b3], &[o3]);
    b.op(HTP_OP_UNARY_GELU_ERF, &[16], &[o3], &[o3]);
    let o3_v = b.view(o3, f32t, 0, [13, 16, 480, t], [4, 52, 6656, 832], 0);
    let h3 = b.t(f32t, [13, 16, 480, t], BUF_C);
    b.op0(HTP_OP_CPY, &[o3_v], &[h3]);

    let h3p = b.view(h3, f32t, 0, [16, 480, 13, t], [52, 832, 4, 399360], 0);
    let h3c = b.t(f32t, [16, 480, 13, t], BUF_C);
    b.op0(HTP_OP_CPY, &[h3p], &[h3c]);
    let wco = b.w(ws, "a.conv_out.weight");
    let h3r = b.view(h3c, f32t, 0, [16 * 480, 13 * t, 1, 1], [4, 30720, 3194880, 3194880], 0);
    let x0 = b.t(f32t, [ENC_EMBD, ENC_TOK, 1, 1], BUF_C);
    b.op0(HTP_OP_MUL_MAT, &[wco, h3r], &[x0]);

    // 位置编码
    let pos_w = b.wview(ws, "a.position_embd.weight", [ENC_EMBD, ENC_POS, 1, 1], [4, ENC_EMBD * 4, ENC_EMBD * 4 * ENC_POS, ENC_EMBD * 4 * ENC_POS], 0);
    let pos = b.t(f32t, [ENC_EMBD, ENC_TOK, 1, 1], BUF_C);
    b.op0(HTP_OP_REPEAT, &[pos_w], &[pos]);
    b.op0(HTP_OP_ADD, &[x0, pos], &[x0]);

    // ---- 24 层 ViT
    let mut x = x0;
    let n_h = ENC_TOK;
    let q_nb = [4, 256, 4096, 425984];
    for il in 0..ENC_LAYERS {
        let p = format!("a.blk.{il}.");
        let ln1w = b.w(ws, &format!("{p}ln1.weight"));
        let ln1b = b.w(ws, &format!("{p}ln1.bias"));
        let qw = b.w(ws, &format!("{p}attn_q.weight"));
        let kw = b.w(ws, &format!("{p}attn_k.weight"));
        let vw = b.w(ws, &format!("{p}attn_v.weight"));
        let qb = b.w(ws, &format!("{p}attn_q.bias"));
        let kb = b.w(ws, &format!("{p}attn_k.bias"));
        let vb = b.w(ws, &format!("{p}attn_v.bias"));
        let ow = b.w(ws, &format!("{p}attn_out.weight"));
        let ob = b.w(ws, &format!("{p}attn_out.bias"));
        let ln2w = b.w(ws, &format!("{p}ln2.weight"));
        let ln2b = b.w(ws, &format!("{p}ln2.bias"));
        let upw = b.w(ws, &format!("{p}ffn_up.weight"));
        let upb = b.w(ws, &format!("{p}ffn_up.bias"));
        let dnw = b.w(ws, &format!("{p}ffn_down.weight"));
        let dnb = b.w(ws, &format!("{p}ffn_down.bias"));

        // LN1 + qkv
        let n = b.t(f32t, [ENC_EMBD, n_h, 1, 1], BUF_C);
        b.op(HTP_OP_NORM, &[925353388], &[x], &[n]);
        b.op0(HTP_OP_MUL, &[n, ln1w], &[n]);
        b.op0(HTP_OP_ADD, &[n, ln1b], &[n]);
        let q = b.t(f32t, [ENC_EMBD, n_h, 1, 1], BUF_C);
        let k = b.t(f32t, [ENC_EMBD, n_h, 1, 1], BUF_C);
        let v = b.t(f32t, [ENC_EMBD, n_h, 1, 1], BUF_C);
        b.op0(HTP_OP_MUL_MAT_NX, &[qw, kw, vw, n], &[q, k, v]);
        b.op0(HTP_OP_ADD, &[q, qb], &[q]);
        b.op0(HTP_OP_ADD, &[k, kb], &[k]);
        b.op0(HTP_OP_ADD, &[v, vb], &[v]);

        let kf = b.view(k, f32t, 0, [ENC_DK, ENC_HEAD, n_h, 1], q_nb, 0);
        let vf = b.view(v, f32t, 0, [ENC_DK, ENC_HEAD, n_h, 1], q_nb, 0);
        let k16 = b.t(f16t, [ENC_DK, ENC_HEAD, n_h, 1], BUF_C);
        let v16 = b.t(f16t, [ENC_DK, ENC_HEAD, n_h, 1], BUF_C);
        b.op0(HTP_OP_CPY, &[kf, k16], &[k16]);
        b.op0(HTP_OP_CPY, &[vf, v16], &[v16]);

        let qp = b.view(q, f32t, 0, [ENC_DK, n_h, ENC_HEAD, 1], [4, 4096, 256, 425984], 0);
        let kp_v = b.view(k16, f16t, 0, [ENC_DK, n_h, ENC_HEAD, 1], [2, 2048, 128, 212992], 0);
        let vp_v = b.view(v16, f16t, 0, [ENC_DK, n_h, ENC_HEAD, 1], [2, 2048, 128, 212992], 0);
        let fa = b.t(f32t, [ENC_DK, ENC_HEAD, n_h, 1], BUF_C);
        b.op(HTP_OP_FLASH_ATTN_EXT, &[1040187392, 0, 0, 10], &[qp, kp_v, vp_v, mask], &[fa]);

        // o_proj + 残差
        let ao = b.view(fa, f32t, 0, [ENC_EMBD, n_h, 1, 1], [4, 4096, 425984, 425984], 0);
        let hh = b.t(f32t, [ENC_EMBD, n_h, 1, 1], BUF_C);
        b.op0(HTP_OP_MUL_MAT_ADD, &[ow, ao, ob], &[hh]);
        b.op0(HTP_OP_ADD, &[hh, x], &[hh]);

        // LN2 + FFN（up → gelu_erf → down）+ 残差
        let n2 = b.t(f32t, [ENC_EMBD, n_h, 1, 1], BUF_C);
        b.op(HTP_OP_NORM, &[925353388], &[hh], &[n2]);
        b.op0(HTP_OP_MUL, &[n2, ln2w], &[n2]);
        b.op0(HTP_OP_ADD, &[n2, ln2b], &[n2]);
        let up = b.t(f32t, [ENC_FFN, n_h, 1, 1], BUF_C);
        b.op0(HTP_OP_MUL_MAT_ADD, &[upw, n2, upb], &[up]);
        b.op(HTP_OP_UNARY_GELU_ERF, &[16], &[up], &[up]);
        let dn = b.t(f32t, [ENC_EMBD, n_h, 1, 1], BUF_C);
        b.op0(HTP_OP_MUL_MAT_ADD, &[dnw, up, dnb], &[dn]);
        let xn = b.t(f32t, [ENC_EMBD, n_h, 1, 1], BUF_C);
        b.op0(HTP_OP_ADD, &[hh, dn], &[xn]);
        x = xn;
    }

    // ---- post_ln + projector
    let pn = b.t(f32t, [ENC_EMBD, n_h, 1, 1], BUF_C);
    b.op(HTP_OP_NORM, &[925353388], &[x], &[pn]);
    let plw = b.w(ws, "a.post_ln.weight");
    let plb = b.w(ws, "a.post_ln.bias");
    b.op0(HTP_OP_MUL, &[pn, plw], &[pn]);
    b.op0(HTP_OP_ADD, &[pn, plb], &[pn]);
    let ml1w = b.w(ws, "mm.a.mlp.1.weight");
    let ml1b = b.w(ws, "mm.a.mlp.1.bias");
    let ml2w = b.w(ws, "mm.a.mlp.2.weight");
    let ml2b = b.w(ws, "mm.a.mlp.2.bias");
    let m1 = b.t(f32t, [ENC_EMBD, n_h, 1, 1], BUF_C);
    b.op0(HTP_OP_MUL_MAT_ADD, &[ml1w, pn, ml1b], &[m1]);
    b.op(HTP_OP_UNARY_GELU_ERF, &[16], &[m1], &[m1]);
    let proj = b.t(f32t, [ENC_PROJ, n_h, 1, 1], BUF_C);
    b.op0(HTP_OP_MUL_MAT_ADD, &[ml2w, m1, ml2b], &[proj]);

    let built = b.finish(kp);
    let proj_off = built.tensors[proj as usize].off;
    EncoderGraph { built, mel, mask, out: proj, proj_off }
}

// ---------------------------------------------------------------------------
// LLM 图：prefill 桶（embd f32 [2048,L] → logits [151936]）与 decode（token id i32 [1] → logits）

pub const LLM_EMBD: u32 = 2048;
pub const LLM_FFN: u32 = 6144;
pub const LLM_N_HEAD: u32 = 16;
pub const LLM_N_KV: u32 = 8;
pub const LLM_DK: u32 = 128;
pub const LLM_LAYERS: u32 = 28;
pub const LLM_CTX: u32 = 1024;
pub const LLM_VOCAB: u32 = 151936;
pub const KV_ROW_BYTES: u64 = (LLM_EMBD / 2 / 32) as u64 * 34; // 1088
pub const KV_LAYER_BYTES: u64 = KV_ROW_BYTES * LLM_CTX as u64; // 1114112
pub const LLM_MAX_L: u32 = 448;
/// ROPE 的 16 个 op_params（theta=1e6, n_dims=128, neox, n_ctx_orig=65536, yarnext…，照 A dump）
pub const LLM_ROPE_PARAMS: [i32; 16] =
    [0, 128, 40, 0, 65536, 1232348160, 1065353216, 0, 1065353216, 1107296256, 1065353216, 24, 20, 20, 0, 0];
/// ROPE_FWHT 的 params：params[0] = FWHT 的 chunk（= 头维 128），其余同 ROPE。
pub const LLM_ROPE_FWHT_PARAMS: [i32; 16] =
    [128, 128, 40, 0, 65536, 1232348160, 1065353216, 0, 1065353216, 1107296256, 1065353216, 24, 20, 20, 0, 0];

/// 桶 L 的 KV 视图长度（A: round_up(L,256)）与 mask 形状。
pub fn n_kv_for(l: u32) -> u32 {
    l.div_ceil(256) * 256
}

pub struct LlmGraph {
    pub built: Built,
    pub input: u16,     // prefill: embd [2048,L]；decode: tokens i32 [1]
    pub mask: u16,
    pub pos: u16,
    pub kidx: u16,
    pub vidx: u16,
    pub out_ids: u16,
    pub out: u16,
    pub out_off: u64,
    pub l: u32,
}

struct Llm<'a> {
    ws: &'a WeightSet,
    kv_k: Vec<u16>,
    kv_v: Vec<u16>,
    mask: u16,
    pos: u16,
    kidx: u16,
    vidx: u16,
    m: u32,
    n_kv: u32,
    fuse_swiglu: bool,
    unfuse_down: bool,
}

impl<'a> Llm<'a> {
    fn new(b: &mut Builder, ws: &'a WeightSet, m: u32, n_kv: u32, fuse_swiglu: bool, unfuse_down: bool) -> Llm<'a> {
        let mut kv_k = Vec::new();
        let mut kv_v = Vec::new();
        for il in 0..LLM_LAYERS {
            let k = b.t_at(HTP_TYPE_Q8_0, [LLM_EMBD / 2, LLM_CTX, 1, 1], BUF_KV, il as u64 * 2 * KV_LAYER_BYTES);
            let v = b.t_at(HTP_TYPE_Q8_0, [LLM_EMBD / 2, LLM_CTX, 1, 1], BUF_KV, (il as u64 * 2 + 1) * KV_LAYER_BYTES);
            kv_k.push(k);
            kv_v.push(v);
        }
        let mask = b.t_at(HTP_TYPE_F16, [n_kv, m, 1, 1], BUF_IO, LLM_IO_MASK);
        let pos = b.t_at(HTP_TYPE_I32, [4 * m, 1, 1, 1], BUF_IO, LLM_IO_POS);
        let kidx = b.t_at(HTP_TYPE_I64, [m, 1, 1, 1], BUF_IO, LLM_IO_KIDX);
        let vidx = b.t_at(HTP_TYPE_I64, [m, 1, 1, 1], BUF_IO, LLM_IO_VIDX);
        Llm { ws, kv_k, kv_v, mask, pos, kidx, vidx, m, n_kv, fuse_swiglu, unfuse_down }
    }

    /// 一层 transformer；plain_o=true 时 o_proj 不带残差加（第 27 层，接 out-row 尾部）。
    fn layer(&mut self, b: &mut Builder, il: u32, x: u16, plain_o: bool) -> u16 {
        let p = format!("blk.{il}.");
        let m = self.m;
        let d = HTP_TYPE_F32;
        let q = b.t(d, [LLM_EMBD, m, 1, 1], BUF_C);
        let v = b.t(d, [LLM_EMBD / 2, m, 1, 1], BUF_C);
        let k = b.t(d, [LLM_EMBD / 2, m, 1, 1], BUF_C);
        let w = |name: &str| self.ws.get(&format!("{p}{name}"));
        let t_q = b.push_w(w("attn_q.weight"));
        let t_v = b.push_w(w("attn_v.weight"));
        let t_k = b.push_w(w("attn_k.weight"));
        let t_norm = b.push_w(w("attn_norm.weight"));
        b.op0(HTP_OP_MUL_MAT_NX, &[t_q, t_v, t_k, x, t_norm], &[q, v, k]);

        // q: [128,16,m] 视图 → RMS_NORM+MUL → ROPE+FWHT（hadamard 融进 rope）
        let qv = b.view(q, d, 0, [LLM_DK, LLM_N_HEAD, m, 1], [4, 512, 8192, 8192 * m], 0);
        let qn = b.push_w(w("attn_q_norm.weight"));
        b.op(HTP_OP_RMS_NORM_MUL, &[897988541], &[qv, qn], &[qv]);
        b.op(HTP_OP_ROPE_FWHT, &LLM_ROPE_FWHT_PARAMS, &[qv, self.pos], &[qv]);
        let qh = b.view(q, d, 0, [LLM_DK, LLM_N_HEAD * m, 1, 1], [4, 512, 512 * LLM_N_HEAD * m, 512 * LLM_N_HEAD * m], 0);

        // k: [128,8,m] → norm → rope+fwht
        let kv = b.view(k, d, 0, [LLM_DK, LLM_N_KV, m, 1], [4, 512, 4096, 4096 * m], 0);
        let kn = b.push_w(w("attn_k_norm.weight"));
        b.op(HTP_OP_RMS_NORM_MUL, &[897988541], &[kv, kn], &[kv]);
        b.op(HTP_OP_ROPE_FWHT, &LLM_ROPE_FWHT_PARAMS, &[kv, self.pos], &[kv]);

        // KV 写回（q8_0 cache）：k 已经过 fwht（在 rope 里），v 的 fwht（64 一组）融进 SET_ROWS
        b.op0(HTP_OP_SET_ROWS, &[k, self.kidx, self.kv_k[il as usize]], &[self.kv_k[il as usize]]);
        b.op(HTP_OP_SET_ROWS_FWHT, &[64], &[v, self.vidx, self.kv_v[il as usize]], &[self.kv_v[il as usize]]);

        // FA
        let qp = b.view(qh, d, 0, [LLM_DK, m, LLM_N_HEAD, 1], [4, 8192, 512, 8192 * m], 0);
        let kp = b.view(self.kv_k[il as usize], HTP_TYPE_Q8_0, 0, [LLM_DK, self.n_kv, LLM_N_KV, 1], [34, 1088, 136, KV_LAYER_BYTES as u32], 0);
        let vp = b.view(self.kv_v[il as usize], HTP_TYPE_Q8_0, 0, [LLM_DK, self.n_kv, LLM_N_KV, 1], [34, 1088, 136, KV_LAYER_BYTES as u32], 0);
        let ao = b.t(d, [LLM_DK, LLM_N_HEAD, m, 1], BUF_C);
        b.op(HTP_OP_FLASH_ATTN_EXT, &[1035273459, 0, 0, 10], &[qp, kp, vp, self.mask], &[ao]);
        // 注意力输出反向 hadamard（64 块）+ o_proj(+残差)
        let aoh = b.t(d, [64, 32 * m, 1, 1], BUF_C);
        let aor = b.view(ao, d, 0, [64, 32 * m, 1, 1], [4, 256, 256 * 32 * m, 256 * 32 * m], 0);
        b.op(HTP_OP_HADAMARD, &[0, 1], &[aor], &[aoh]);
        let aov = b.view(aoh, d, 0, [LLM_EMBD, m, 1, 1], [4, 8192, 8192 * m, 8192 * m], 0);
        let ow = b.push_w(w("attn_output.weight"));
        let h = b.t(d, [LLM_EMBD, m, 1, 1], BUF_C);
        if plain_o {
            b.op0(HTP_OP_MUL_MAT, &[ow, aov], &[h]);
            return h;
        }
        b.op0(HTP_OP_MUL_MAT_ADD, &[ow, aov, x], &[h]);

        // FFN
        let fg = b.push_w(w("ffn_gate.weight"));
        let fu = b.push_w(w("ffn_up.weight"));
        let fnw = b.push_w(w("ffn_norm.weight"));
        let fd = b.push_w(w("ffn_down.weight"));
        if self.fuse_swiglu {
            let sw = b.t(d, [LLM_FFN, m, 1, 1], BUF_C);
            b.op0(HTP_OP_MUL_MAT_NX_SWIGLU, &[fg, fu, h, fnw], &[sw]);
            let xn = b.t(d, [LLM_EMBD, m, 1, 1], BUF_C);
            if self.unfuse_down {
                let dn = b.t(d, [LLM_EMBD, m, 1, 1], BUF_C);
                b.op0(HTP_OP_MUL_MAT, &[fd, sw], &[dn]);
                b.op0(HTP_OP_ADD, &[dn, h], &[xn]);
            } else {
                b.op0(HTP_OP_MUL_MAT_ADD, &[fd, sw, h], &[xn]);
            }
            xn
        } else {
            let gate = b.t(d, [LLM_FFN, m, 1, 1], BUF_C);
            let up = b.t(d, [LLM_FFN, m, 1, 1], BUF_C);
            b.op0(HTP_OP_MUL_MAT_NX, &[fg, fu, h, fnw], &[gate, up]);
            let sw = b.t(d, [512, 12, 1, 1], BUF_C);
            let gv = b.view(gate, d, 0, [512, 12, 1, 1], [4, 2048, 24576, 24576], 0);
            let uv = b.view(up, d, 0, [512, 12, 1, 1], [4, 2048, 24576, 24576], 0);
            b.op(HTP_OP_GLU_SWIGLU, &[2], &[gv, uv], &[sw]);
            let swv = b.view(sw, d, 0, [LLM_FFN, m, 1, 1], [4, 24576, 24576 * m, 24576 * m], 0);
            let xn = b.t(d, [LLM_EMBD, m, 1, 1], BUF_C);
            b.op0(HTP_OP_MUL_MAT_ADD, &[fd, swv, h], &[xn]);
            xn
        }
    }
}

// IO 区布局（prefill 与 decode 共用同一 IO buffer 的静态偏移）
pub const LLM_IO_MASK: u64 = 0;
pub const LLM_IO_POS: u64 = 512 * 1024;      // mask 最大 512*448*2 = 458752
pub const LLM_IO_KIDX: u64 = 520 * 1024;
pub const LLM_IO_VIDX: u64 = 528 * 1024;
pub const LLM_IO_OUTIDS: u64 = 536 * 1024;
pub const LLM_IO_EMBD: u64 = 540 * 1024;     // 448*2048*4 = 3670016
pub const LLM_IO_LOGITS: u64 = 540 * 1024 + 448 * 2048 * 4 + 4096;
/// verify 图的最大行数（投机解码：anchor + 7 draft）。
pub const LLM_VERIFY_M: u32 = 8;
/// dflash2 draft 的 target hidden tap：draft gguf 的 `dflash.target_layers` = [2, 14, 25] = 层**输入**索引。
pub const LLM_TAP_LAYERS: [u32; 3] = [2, 14, 25];
/// 每路 tap 区大小（[2048, LLM_MAX_L] f32）：行数取最大桶，小图只用前 m 行。
pub const LLM_TAP_BYTES: u64 = LLM_EMBD as u64 * 4 * LLM_MAX_L as u64;
/// 3 路 tap 区（放在 logits 之后，host 读完 logits 才读它）。
pub const LLM_IO_TAP: u64 = LLM_IO_LOGITS + LLM_VOCAB as u64 * 4 * LLM_VERIFY_M as u64 + 4096;
/// logits 区放得下 verify 的 m 行（prefill/decode 只用第一行）；tap 区放得下最大桶的行数。
pub const LLM_IO_BYTES: u64 = LLM_IO_TAP + LLM_TAP_BYTES * LLM_TAP_LAYERS.len() as u64 + 4096;

/// 尾部：out-row（GET_ROWS×2 + ADD；all_rows 时直接 ADD 两路残差）→ ffn27 → output_norm → LM head。
/// m = 行数：prefill/decode 只出 1 行 out-row（all_rows=false），verify 出全部 m 行（all_rows=true）。
fn emit_tail(b: &mut Builder, ws: &WeightSet, h27: u16, x26: u16, out_ids: Option<u16>, m: u32) -> u16 {
    let d = HTP_TYPE_F32;
    let t1 = b.t(d, [LLM_EMBD, m, 1, 1], BUF_C);
    match out_ids {
        Some(ids) => {
            let t2 = b.t(d, [LLM_EMBD, 1, 1, 1], BUF_C);
            b.op0(HTP_OP_GET_ROWS, &[h27, ids], &[t1]);
            b.op0(HTP_OP_GET_ROWS, &[x26, ids], &[t2]);
            b.op0(HTP_OP_ADD, &[t1, t2], &[t1]);
        }
        None => {
            b.op0(HTP_OP_ADD, &[h27, x26], &[t1]);
        }
    }
    let fg = b.w(ws, "blk.27.ffn_gate.weight");
    let fu = b.w(ws, "blk.27.ffn_up.weight");
    let fnw = b.w(ws, "blk.27.ffn_norm.weight");
    let fd = b.w(ws, "blk.27.ffn_down.weight");
    let gate = b.t(d, [LLM_FFN, m, 1, 1], BUF_C);
    let up = b.t(d, [LLM_FFN, m, 1, 1], BUF_C);
    b.op0(HTP_OP_MUL_MAT_NX, &[fg, fu, t1, fnw], &[gate, up]);
    let sw = b.t(d, [512, 12, m, 1], BUF_C);
    let gv = b.view(gate, d, 0, [512, 12, m, 1], [4, 2048, 24576, 24576 * m], 0);
    let uv = b.view(up, d, 0, [512, 12, m, 1], [4, 2048, 24576, 24576 * m], 0);
    b.op(HTP_OP_GLU_SWIGLU, &[2], &[gv, uv], &[sw]);
    let swv = b.view(sw, d, 0, [LLM_FFN, m, 1, 1], [4, 24576, 24576 * m, 24576 * m], 0);
    let rn = b.t(d, [LLM_EMBD, m, 1, 1], BUF_C);
    b.op0(HTP_OP_MUL_MAT_ADD, &[fd, swv, t1], &[rn]);
    let onw = b.w(ws, "output_norm.weight");
    b.op(HTP_OP_RMS_NORM_MUL, &[897988541], &[rn, onw], &[rn]);
    let oww = b.w(ws, "output.weight");
    let out = b.t_at(d, [LLM_VOCAB, m, 1, 1], BUF_IO, LLM_IO_LOGITS);
    b.op0(HTP_OP_MUL_MAT, &[oww, rn], &[out]);
    out
}

/// 三张 LLM 图的差别：谁喂 embd（prefill/verify 是 host 注入的 f32 行，decode 是 token id + GET_ROWS）、
/// 尾部出几行（verify 出 m 行，其余 1 行）、FFN 是否融合 swiglu（decode 的 M=1 走 HVX 量化路径）。
#[derive(Clone, Copy, PartialEq)]
enum LlmKind {
    Prefill,
    Verify,
    Decode,
}

/// prefill 桶：embd f32 [2048, l] → logits [151936]（out_row 由 out_ids 指定）。
pub fn build_prefill(ws: &WeightSet, kp: &KpTable, l: u32) -> LlmGraph {
    build_prefill_shape(ws, kp, l, n_kv_for(l))
}

/// 同 prefill，但 KV 视图/掩码宽度显式给 `n_kv`（前缀缓存：本次只算 l 行，KV 里已有前面 n_kv-l 行）。
pub fn build_prefill_shape(ws: &WeightSet, kp: &KpTable, l: u32, n_kv: u32) -> LlmGraph {
    build_llm(ws, kp, l, n_kv, LlmKind::Prefill)
}

/// verify：embd f32 [2048, m] → logits [151936, m]（m 行各出一组，尾部不再挑 out-row）。
pub fn build_verify(ws: &WeightSet, kp: &KpTable, m: u32, n_kv: u32) -> LlmGraph {
    build_llm(ws, kp, m, n_kv, LlmKind::Verify)
}

/// decode：token id i32 [1] → logits [151936]（KV 读 n_kv 行，mask 由 host 每步改写）。
pub fn build_decode(ws: &WeightSet, kp: &KpTable, n_kv: u32) -> LlmGraph {
    build_llm(ws, kp, 1, n_kv, LlmKind::Decode)
}

fn build_llm(ws: &WeightSet, kp: &KpTable, l: u32, n_kv: u32, kind: LlmKind) -> LlmGraph {
    let mut b = Builder::new();
    let (input, embd, out_ids): (u16, Option<u16>, Option<u16>) = match kind {
        LlmKind::Decode => {
            let tokens = b.t_at(HTP_TYPE_I32, [1, 1, 1, 1], BUF_IO, LLM_IO_EMBD);
            let out_ids = b.t_at(HTP_TYPE_I32, [1, 1, 1, 1], BUF_IO, LLM_IO_OUTIDS);
            (tokens, None, Some(out_ids)) // embd 由 GET_ROWS 下拉（见下）
        }
        _ => {
            // embd 由 host 注入 F32（text 行反量化 + audio 行来自 encoder）
            let embd = b.t_at(HTP_TYPE_F32, [LLM_EMBD, l, 1, 1], BUF_IO, LLM_IO_EMBD);
            let out_ids = if kind == LlmKind::Verify { None } else { Some(b.t_at(HTP_TYPE_I32, [1, 1, 1, 1], BUF_IO, LLM_IO_OUTIDS)) };
            (embd, Some(embd), out_ids)
        }
    };
    let fuse_swiglu = kind != LlmKind::Decode;
    let unfuse_down = kind == LlmKind::Prefill && l == 448;
    let mut llm = Llm::new(&mut b, ws, l, n_kv, fuse_swiglu, unfuse_down);
    let embd = embd.unwrap_or_else(|| {
        let e = b.t(HTP_TYPE_F32, [LLM_EMBD, 1, 1, 1], BUF_C);
        let te = b.w(ws, "token_embd.weight");
        b.op0(HTP_OP_GET_ROWS, &[te, input], &[e]);
        e
    });
    let mut x = embd;
    let mut x26 = 0u16;
    for il in 0..LLM_LAYERS {
        emit_tap(&mut b, il, x, l);
        if il == LLM_LAYERS - 1 {
            x26 = x;
        }
        x = llm.layer(&mut b, il, x, il == LLM_LAYERS - 1);
    }
    // out-row 只有 1 行；verify 出全部 l 行
    let out = emit_tail(&mut b, ws, x, x26, out_ids, if kind == LlmKind::Verify { l } else { 1 });
    let mask = llm.mask;
    let pos = llm.pos;
    let kidx = llm.kidx;
    let vidx = llm.vidx;
    let built = b.finish(kp);
    let out_off = built.tensors[out as usize].off;
    LlmGraph { built, input, mask, pos, kidx, vidx, out_ids: out_ids.unwrap_or(u16::MAX), out, out_off, l }
}

/// 层 il 的输入（x，[2048, m]）如果是 draft 的 tap 层，就拷一份进 IO 的 tap 区（第 k 路）。
fn emit_tap(b: &mut Builder, il: u32, x: u16, m: u32) {
    let Some(k) = LLM_TAP_LAYERS.iter().position(|&t| t == il) else { return };
    let dst = b.t_at(HTP_TYPE_F32, [LLM_EMBD, m, 1, 1], BUF_IO, LLM_IO_TAP + k as u64 * LLM_TAP_BYTES);
    b.op0(HTP_OP_CPY, &[x], &[dst]);
}

// ---------------------------------------------------------------------------
// dflash2 draft 图：inject（target 3 路 tap → fc → enc.output_norm → 5 层 K/V 写 draft KV）
// 与 main（8 行 noise block 前向：attn/ffn 的 2-tap 分组动态 conv + 块内非因果 FA → 共享 target head）。
// 权重来自 draft gguf（张量名加 `draft.` 前缀）；head 复用 target 的 `output.weight`（BUF_DWT）。

pub const D_EMBD: u32 = 2048;
pub const D_FFN: u32 = 6144;
pub const D_N_HEAD: u32 = 16;
pub const D_N_KV: u32 = 8;
pub const D_DK: u32 = 128;
pub const D_LAYERS: u32 = 5;
pub const D_CTX: u32 = 1024;
pub const D_VOCAB: u32 = 151936;
/// draft block 的行数（`[id_last, mask×7]`）。
pub const D_BLK: u32 = 8;
/// inject 图的 IO 区按 64 行预留（pad 行的 KV 索引指向垃圾槽）；图本身按 D_INJ_M / D_INJ_M8 两档建。
pub const D_INJ_M: u32 = 64;
/// 投机轮里每轮只 inject 接受的位置（≤8 行）→ 小桶图（M=64 的行数白算 8 倍）。
pub const D_INJ_M8: u32 = 8;
/// draft KV：f16 [1024, D_CTX+1]；最后一行是 pad 垃圾槽（永不进 FA 视野）。
pub const D_KV_ROWS: u32 = D_CTX + 1;
pub const D_KV_ROW_BYTES: u64 = D_EMBD as u64 * 2;
pub const D_KV_LAYER_BYTES: u64 = D_KV_ROW_BYTES * D_KV_ROWS as u64;
pub const D_EPS: i32 = 897988541; // 1e-6 f32
/// draft 的 RoPE：普通 NeoX（draft gguf 的 sections [64,0,0,0] 在 target 是 M-RoPE 时等价于普通 RoPE）。
pub const D_ROPE_PARAMS: [i32; 16] =
    [0, 128, 2, 0, 65536, 1232348160, 1065353216, 0, 1065353216, 1107296256, 1065353216, 0, 0, 0, 0, 0];
/// draft 图里 target head 的权重 buffer id。
pub const BUF_DWT: u8 = 4;

pub const D_IO_EMBD: u64 = 0; // f32 [2048, 8]
pub const D_IO_MASK: u64 = 64 * 1024; // f16 [1024, 8]
pub const D_IO_POS: u64 = 96 * 1024; // i32 [64]（main 只用 8）
pub const D_IO_KIDX: u64 = 100 * 1024; // i64 [64]
pub const D_IO_VIDX: u64 = 104 * 1024; // i64 [64]
pub const D_IO_ZERO: u64 = 112 * 1024; // f32 [2048] 零行（conv 左 pad）
pub const D_IO_INP: u64 = 128 * 1024; // f32 [6144, 64]（inject 输入）
pub const D_IO_LOGITS: u64 = D_IO_INP + D_EMBD as u64 * 3 * 4 * D_INJ_M as u64 + 4096; // f32 [151936, 8]
/// selector 的 gate = selector_hidden[256,2048] @ output_norm 后的 hidden（[256, 8] f32），host 走格子用。
pub const D_IO_GATE: u64 = D_IO_LOGITS + D_VOCAB as u64 * 4 * D_BLK as u64 + 4096;
pub const D_IO_BYTES: u64 = D_IO_GATE + 256 * 4 * D_BLK as u64 + 4096;
/// 诊断（QAS_DRAFT_DBG=1 时才建）：中间张量 CPY 到 IO 尾部的槽位（每槽 256 KiB）。
pub const D_IO_DBG: u64 = D_IO_BYTES;
pub const D_DBG_SLOTS: u32 = 24;
pub const D_DBG_SLOT: u64 = 512 * 1024;
pub const D_DBG_BYTES: u64 = D_DBG_SLOTS as u64 * D_DBG_SLOT;

fn dbg_on() -> bool {
    std::env::var("QAS_DRAFT_DBG").is_ok()
}

fn dbg_slot(b: &mut Builder, k: u32, t: u16, ne: [u32; 4]) {
    if !dbg_on() {
        return;
    }
    let dst = b.t_at(HTP_TYPE_F32, ne, BUF_IO, D_IO_DBG + k as u64 * D_DBG_SLOT);
    b.op0(HTP_OP_CPY, &[t], &[dst]);
}

pub struct DraftGraph {
    pub built: Built,
    pub input: u16,
    pub mask: u16,
    pub pos: u16,
    pub kidx: u16,
    pub vidx: u16,
    pub logits: u16,
}

fn draft_kv(b: &mut Builder, il: u32) -> (u16, u16) {
    let k = b.t_at(HTP_TYPE_F16, [D_EMBD / 2, D_KV_ROWS, 1, 1], BUF_KV, il as u64 * 2 * D_KV_LAYER_BYTES);
    let v = b.t_at(HTP_TYPE_F16, [D_EMBD / 2, D_KV_ROWS, 1, 1], BUF_KV, (il as u64 * 2 + 1) * D_KV_LAYER_BYTES);
    (k, v)
}

/// 2-tap 分组动态 conv 的一个 side：out[r] = w0*x[r] + w1*x[r-1]（块内左 pad 0）。
/// `x`/`dyn_` 都是 [C, m] 行主序；dyn 的排布 = g + 128*(tap + 2*side)（每行 512）。
/// `w = base[c, tap, side] + coeff[g, tap, side, r]`（g = c/16，128 组）；base 已由 host 预扩成 [16,128,m]。
/// `xpad` 是复用的 [2048, m+1] 张量：行 0 = 0（图开头清），行 1..m ← x。
fn draft_conv(b: &mut Builder, ws: &WeightSet, il: u32, kind: &str, x: u16, dyn_: u16, side: u32, xpad: u16, m: u32) -> u16 {
    let d = HTP_TYPE_F32;
    let pad_dst = b.view(xpad, d, 0, [D_EMBD, m, 1, 1], [4, D_EMBD * 4, D_EMBD * 4 * m, D_EMBD * 4 * m], D_EMBD as u64 * 4);
    b.op0(HTP_OP_CPY, &[x], &[pad_dst]);
    let x_shift = b.view(xpad, d, 0, [D_EMBD, m, 1, 1], [4, D_EMBD * 4, D_EMBD * 4 * m, D_EMBD * 4 * m], 0);
    let out = b.t(d, [D_EMBD, m, 1, 1], BUF_C);
    for tap in 0..2u64 {
        let off = side as u64 * 1024 + tap * 512;
        let c = b.view(dyn_, d, 0, [128, m, 1, 1], [4, 2048, 2048 * m, 2048 * m], off);
        let cc = b.t(d, [128, m, 1, 1], BUF_C);
        b.op0(HTP_OP_CPY, &[c], &[cc]);
        let cv = b.view(cc, d, 0, [1, 128, m, 1], [4, 4, 512, 512 * m], 0);
        let w = b.t(d, [16, 128, m, 1], BUF_C);
        b.op0(HTP_OP_REPEAT, &[cv], &[w]);
        let bx = b.w(ws, &format!("draft.blk.{il}.{kind}_conv_base_s{side}t{tap}"));
        b.op0(HTP_OP_ADD, &[w, bx], &[w]);
        let wv = b.view(w, d, 0, [D_EMBD, m, 1, 1], [4, 8192, 8192 * m, 8192 * m], 0);
        let t = if tap == 0 { out } else { b.t(d, [D_EMBD, m, 1, 1], BUF_C) };
        let src = if tap == 0 { x } else { x_shift };
        b.op0(HTP_OP_MUL, &[wv, src], &[t]);
        if tap == 1 {
            b.op0(HTP_OP_ADD, &[out, t], &[out]);
        }
    }
    out
}

/// inject：host 给的 [6144, m]（3 路 target tap 按行拼好）→ fc → enc.output_norm → 5 层 K/V（k 带 norm+RoPE）写 draft KV。
pub fn build_draft_inject(ws: &WeightSet, kp: &KpTable, m: u32) -> DraftGraph {
    let d = HTP_TYPE_F32;
    let mut b = Builder::new();
    let inp = b.t_at(d, [D_EMBD * 3, m, 1, 1], BUF_IO, D_IO_INP);
    let pos = b.t_at(HTP_TYPE_I32, [m, 1, 1, 1], BUF_IO, D_IO_POS);
    let kidx = b.t_at(HTP_TYPE_I64, [m, 1, 1, 1], BUF_IO, D_IO_KIDX);
    let vidx = b.t_at(HTP_TYPE_I64, [m, 1, 1, 1], BUF_IO, D_IO_VIDX);
    let fc = b.w(ws, "draft.fc.weight");
    let g = b.t(d, [D_EMBD, m, 1, 1], BUF_C);
    b.op0(HTP_OP_MUL_MAT, &[fc, inp], &[g]);
    let encn = b.w(ws, "draft.enc.output_norm.weight");
    b.op(HTP_OP_RMS_NORM_MUL, &[D_EPS], &[g, encn], &[g]);
    dbg_slot(&mut b, 0, g, [D_EMBD, m, 1, 1]);
    for il in 0..D_LAYERS {
        let (kvk, kvv) = draft_kv(&mut b, il);
        let wk = b.w(ws, &format!("draft.blk.{il}.attn_k.weight"));
        let wv = b.w(ws, &format!("draft.blk.{il}.attn_v.weight"));
        let k = b.t(d, [D_EMBD / 2, m, 1, 1], BUF_C);
        let v = b.t(d, [D_EMBD / 2, m, 1, 1], BUF_C);
        b.op0(HTP_OP_MUL_MAT, &[wk, g], &[k]);
        b.op0(HTP_OP_MUL_MAT, &[wv, g], &[v]);
        let kn = b.w(ws, &format!("draft.blk.{il}.attn_k_norm.weight"));
        let kv = b.view(k, d, 0, [D_DK, D_N_KV, m, 1], [4, 512, 4096, 4096 * m], 0);
        b.op(HTP_OP_RMS_NORM_MUL, &[D_EPS], &[kv, kn], &[kv]);
        b.op(HTP_OP_ROPE, &D_ROPE_PARAMS, &[kv, pos], &[kv]);
        if il == 0 {
            dbg_slot(&mut b, 1, k, [D_EMBD / 2, m, 1, 1]);
            dbg_slot(&mut b, 2, v, [D_EMBD / 2, m, 1, 1]);
        }
        b.op0(HTP_OP_SET_ROWS, &[k, kidx, kvk], &[kvk]);
        b.op0(HTP_OP_SET_ROWS, &[v, vidx, kvv], &[kvv]);
    }
    let built = b.finish(kp);
    DraftGraph { built, input: inp, mask: u16::MAX, pos, kidx, vidx, logits: u16::MAX }
}

/// main：8 行 noise block（host 注入 target token_embd 的 f32 行）→ 5 层 → 共享 target head → logits [151936, 8]。
/// 块内非因果（mask 由 host 写：位置 0..pos0+7 有效）；K/V 写 draft KV 的 pos0..pos0+7。
pub fn build_draft_main(ws: &WeightSet, wst: &WeightSet, kp: &KpTable, n_kv: u32) -> DraftGraph {
    let d = HTP_TYPE_F32;
    let f16t = HTP_TYPE_F16;
    let m = D_BLK;
    let mut b = Builder::new();
    let embd = b.t_at(d, [D_EMBD, m, 1, 1], BUF_IO, D_IO_EMBD);
    let mask = b.t_at(f16t, [n_kv, m, 1, 1], BUF_IO, D_IO_MASK);
    let pos = b.t_at(HTP_TYPE_I32, [m, 1, 1, 1], BUF_IO, D_IO_POS);
    let kidx = b.t_at(HTP_TYPE_I64, [m, 1, 1, 1], BUF_IO, D_IO_KIDX);
    let vidx = b.t_at(HTP_TYPE_I64, [m, 1, 1, 1], BUF_IO, D_IO_VIDX);
    let zero = b.t_at(d, [D_EMBD, 1, 1, 1], BUF_IO, D_IO_ZERO);
    let xpad = b.t(d, [D_EMBD, m + 1, 1, 1], BUF_C);
    let xpad0 = b.view(xpad, d, 0, [D_EMBD, 1, 1, 1], [4, D_EMBD * 4, D_EMBD * 4, D_EMBD * 4], 0);
    b.op0(HTP_OP_CPY, &[zero], &[xpad0]);
    let mut owt = wst.get("output.weight");
    owt.buf = BUF_DWT;
    let outw = b.push_w(owt);

    let mut x = embd;
    for il in 0..D_LAYERS {
        let p = format!("draft.blk.{il}.");
        let an = b.w(ws, &format!("{p}attn_norm.weight"));
        let a = b.t(d, [D_EMBD, m, 1, 1], BUF_C);
        b.op(HTP_OP_RMS_NORM_MUL, &[D_EPS], &[x, an], &[a]);
        if il == 0 { dbg_slot(&mut b, 3, a, [D_EMBD, m, 1, 1]); }
        let cpa = b.w(ws, &format!("{p}attn_conv_proj.weight"));
        let dyn_a = b.t(d, [512, m, 1, 1], BUF_C);
        b.op0(HTP_OP_MUL_MAT, &[cpa, a], &[dyn_a]);
        if il == 0 { dbg_slot(&mut b, 4, dyn_a, [512, m, 1, 1]); }
        let a2 = draft_conv(&mut b, ws, il, "attn", a, dyn_a, 0, xpad, m);
        if il == 0 { dbg_slot(&mut b, 5, a2, [D_EMBD, m, 1, 1]); }
        let wq = b.w(ws, &format!("{p}attn_q.weight"));
        let wk = b.w(ws, &format!("{p}attn_k.weight"));
        let wv = b.w(ws, &format!("{p}attn_v.weight"));
        let q = b.t(d, [D_EMBD, m, 1, 1], BUF_C);
        let k = b.t(d, [D_EMBD / 2, m, 1, 1], BUF_C);
        let v = b.t(d, [D_EMBD / 2, m, 1, 1], BUF_C);
        b.op0(HTP_OP_MUL_MAT, &[wq, a2], &[q]);
        b.op0(HTP_OP_MUL_MAT, &[wk, a2], &[k]);
        b.op0(HTP_OP_MUL_MAT, &[wv, a2], &[v]);
        let qv = b.view(q, d, 0, [D_DK, D_N_HEAD, m, 1], [4, 512, 8192, 8192 * m], 0);
        let qn = b.w(ws, &format!("{p}attn_q_norm.weight"));
        b.op(HTP_OP_RMS_NORM_MUL, &[D_EPS], &[qv, qn], &[qv]);
        b.op(HTP_OP_ROPE, &D_ROPE_PARAMS, &[qv, pos], &[qv]);
        let kv = b.view(k, d, 0, [D_DK, D_N_KV, m, 1], [4, 512, 4096, 4096 * m], 0);
        let kn = b.w(ws, &format!("{p}attn_k_norm.weight"));
        b.op(HTP_OP_RMS_NORM_MUL, &[D_EPS], &[kv, kn], &[kv]);
        b.op(HTP_OP_ROPE, &D_ROPE_PARAMS, &[kv, pos], &[kv]);
        let (kvk, kvv) = draft_kv(&mut b, il);
        b.op0(HTP_OP_SET_ROWS, &[k, kidx, kvk], &[kvk]);
        b.op0(HTP_OP_SET_ROWS, &[v, vidx, kvv], &[kvv]);
        let qp = b.view(q, d, 0, [D_DK, m, D_N_HEAD, 1], [4, 8192, 512, 8192 * m], 0);
        let kkp = b.view(kvk, f16t, 0, [D_DK, n_kv, D_N_KV, 1], [2, 2048, 256, D_KV_LAYER_BYTES as u32], 0);
        let vvp = b.view(kvv, f16t, 0, [D_DK, n_kv, D_N_KV, 1], [2, 2048, 256, D_KV_LAYER_BYTES as u32], 0);
        if il == 0 {
            dbg_slot(&mut b, 6, q, [D_EMBD, m, 1, 1]);
            dbg_slot(&mut b, 7, k, [D_EMBD / 2, m, 1, 1]);
            dbg_slot(&mut b, 8, v, [D_EMBD / 2, m, 1, 1]);
        }
        let ao = b.t(d, [D_DK, D_N_HEAD, m, 1], BUF_C);
        b.op(HTP_OP_FLASH_ATTN_EXT, &[1035273459, 0, 0, 10], &[qp, kkp, vvp, mask], &[ao]);
        if il == 0 { dbg_slot(&mut b, 9, ao, [D_DK, D_N_HEAD, m, 1]); }
        let aov = b.view(ao, d, 0, [D_EMBD, m, 1, 1], [4, 8192, 8192 * m, 8192 * m], 0);
        let wo = b.w(ws, &format!("{p}attn_output.weight"));
        let o = b.t(d, [D_EMBD, m, 1, 1], BUF_C);
        b.op0(HTP_OP_MUL_MAT, &[wo, aov], &[o]);
        if il == 0 { dbg_slot(&mut b, 10, o, [D_EMBD, m, 1, 1]); }
        let o2 = draft_conv(&mut b, ws, il, "attn", o, dyn_a, 1, xpad, m);
        if il == 0 { dbg_slot(&mut b, 11, o2, [D_EMBD, m, 1, 1]); }
        let ffn_inp = b.t(d, [D_EMBD, m, 1, 1], BUF_C);
        b.op0(HTP_OP_ADD, &[o2, x], &[ffn_inp]);
        if il == 0 { dbg_slot(&mut b, 12, ffn_inp, [D_EMBD, m, 1, 1]); }
        let fnw = b.w(ws, &format!("{p}ffn_norm.weight"));
        let fy = b.t(d, [D_EMBD, m, 1, 1], BUF_C);
        b.op(HTP_OP_RMS_NORM_MUL, &[D_EPS], &[ffn_inp, fnw], &[fy]);
        if il == 0 { dbg_slot(&mut b, 13, fy, [D_EMBD, m, 1, 1]); }
        let cpf = b.w(ws, &format!("{p}ffn_conv_proj.weight"));
        let dyn_f = b.t(d, [512, m, 1, 1], BUF_C);
        b.op0(HTP_OP_MUL_MAT, &[cpf, fy], &[dyn_f]);
        let fy2 = draft_conv(&mut b, ws, il, "ffn", fy, dyn_f, 0, xpad, m);
        if il == 0 { dbg_slot(&mut b, 14, fy2, [D_EMBD, m, 1, 1]); }
        let fg = b.w(ws, &format!("{p}ffn_gate.weight"));
        let fu = b.w(ws, &format!("{p}ffn_up.weight"));
        let gate = b.t(d, [D_FFN, m, 1, 1], BUF_C);
        let up = b.t(d, [D_FFN, m, 1, 1], BUF_C);
        b.op0(HTP_OP_MUL_MAT, &[fg, fy2], &[gate]);
        b.op0(HTP_OP_MUL_MAT, &[fu, fy2], &[up]);
        let sw = b.t(d, [512, 12, m, 1], BUF_C);
        let gv = b.view(gate, d, 0, [512, 12, m, 1], [4, 2048, 24576, 24576 * m], 0);
        let uv = b.view(up, d, 0, [512, 12, m, 1], [4, 2048, 24576, 24576 * m], 0);
        b.op(HTP_OP_GLU_SWIGLU, &[2], &[gv, uv], &[sw]);
        if il == 0 { dbg_slot(&mut b, 15, sw, [512, 12, m, 1]); }
        let swv = b.view(sw, d, 0, [D_FFN, m, 1, 1], [4, 24576, 24576 * m, 24576 * m], 0);
        let fd = b.w(ws, &format!("{p}ffn_down.weight"));
        let dn = b.t(d, [D_EMBD, m, 1, 1], BUF_C);
        b.op0(HTP_OP_MUL_MAT, &[fd, swv], &[dn]);
        if il == 0 { dbg_slot(&mut b, 16, dn, [D_EMBD, m, 1, 1]); }
        let dn2 = draft_conv(&mut b, ws, il, "ffn", dn, dyn_f, 1, xpad, m);
        if il == 0 { dbg_slot(&mut b, 17, dn2, [D_EMBD, m, 1, 1]); }
        let xn = b.t(d, [D_EMBD, m, 1, 1], BUF_C);
        b.op0(HTP_OP_ADD, &[dn2, ffn_inp], &[xn]);
        if il == 0 { dbg_slot(&mut b, 18, xn, [D_EMBD, m, 1, 1]); }
        x = xn;
    }
    let onw = b.w(ws, "draft.output_norm.weight");
    let xr = b.t(d, [D_EMBD, m, 1, 1], BUF_C);
    b.op(HTP_OP_RMS_NORM_MUL, &[D_EPS], &[x, onw], &[xr]);
    dbg_slot(&mut b, 19, xr, [D_EMBD, m, 1, 1]);
    let logits = b.t_at(d, [D_VOCAB, m, 1, 1], BUF_IO, D_IO_LOGITS);
    b.op0(HTP_OP_MUL_MAT, &[outw, xr], &[logits]);
    let selh = b.w(ws, "draft.selector_hidden.weight");
    let gate = b.t_at(d, [256, m, 1, 1], BUF_IO, D_IO_GATE);
    b.op0(HTP_OP_MUL_MAT, &[selh, xr], &[gate]);
    let built = b.finish(kp);
    DraftGraph { built, input: embd, mask, pos, kidx, vidx, logits }
}
