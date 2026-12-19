//! 内核参数求解器：llama.cpp `ggml-hexagon/htp-kparams.cpp` 的 Rust 移植（只覆盖本项目图用到的
//! opcode 与分支）。输出与 C++ 求解器逐字节相同（门：`kp-gen --all` 与 `src/kparams.bin` 比对）。
//!
//! 会话口径照真机 probe：n_hvx 6 / n_hmx 1 / vtcm 8 MB（可用 = (raw - 128) & ~127）/ mdev 1。

use crate::htp::*;

// ---------------------------------------------------------------- ggml 张量视图

#[derive(Clone, Copy, Default)]
pub struct T {
    pub ty: u32,
    pub flags: u32,
    pub ne: [i64; 4],
    pub nb: [i64; 4],
}

pub struct Op<'a> {
    pub opcode: u32,
    pub params: [i32; 16],
    pub src: Vec<&'a T>,
    pub dst: &'a T,
    pub outputs: Vec<&'a T>,
}

impl T {
    pub fn nrows(&self) -> i64 {
        self.ne[1] * self.ne[2] * self.ne[3]
    }
    pub fn is_vector(&self) -> bool {
        self.ne[1] == 1 && self.ne[2] == 1 && self.ne[3] == 1
    }
    pub fn is_matrix(&self) -> bool {
        self.ne[2] == 1 && self.ne[3] == 1
    }
    pub fn is_3d(&self) -> bool {
        self.ne[3] == 1
    }
    pub fn same_shape(&self, o: &T) -> bool {
        self.ne == o.ne
    }
    fn contig_m_n(&self, m: usize, n: usize) -> bool {
        let mut next_nb = type_size(self.ty);
        if self.ne[0] != blck_size(self.ty) as i64 && self.nb[0] != next_nb {
            return false;
        }
        next_nb *= self.ne[0] / blck_size(self.ty) as i64;
        for i in 1..n {
            if i > m {
                if self.ne[i] != 1 && self.nb[i] != next_nb {
                    return false;
                }
                next_nb *= self.ne[i];
            } else {
                next_nb = self.ne[i] * self.nb[i];
            }
        }
        true
    }
    pub fn is_contiguous(&self) -> bool {
        self.contig_m_n(0, 4)
    }
    pub fn is_contiguous_1(&self) -> bool {
        self.contig_m_n(1, 4)
    }
    pub fn is_contiguous_to_2(&self) -> bool {
        self.contig_m_n(0, 2)
    }
    pub fn is_contiguous_rows(&self) -> bool {
        self.ne[0] == blck_size(self.ty) as i64 || self.nb[0] == type_size(self.ty)
    }
}

/// ggml 类型表：(每 block 元素数, 每 block 字节数)
pub fn type_block(ty: u32) -> (u64, u64) {
    match ty {
        0 => (1, 4),    // F32
        1 => (1, 2),    // F16
        2 => (32, 18),  // Q4_0
        3 => (32, 20),  // Q4_1
        6 => (32, 22),  // Q5_0
        7 => (32, 24),  // Q5_1
        8 => (32, 34),  // Q8_0
        9 => (32, 36),  // Q8_1
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        15 => (256, 292), // Q8_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 98),  // IQ3_XXS
        19 => (256, 50),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        24 => (1, 1),     // I8
        25 => (1, 2),     // I16
        26 => (1, 4),     // I32
        27 => (1, 8),     // I64
        28 => (1, 8),     // F64
        29 => (256, 56),  // IQ1_M
        30 => (1, 2),     // BF16
        34 => (256, 54),  // TQ1_0
        35 => (256, 66),  // TQ2_0
        39 => (32, 17),   // MXFP4
        _ => panic!("kpsolve: unsupported ggml type {ty}"),
    }
}

pub fn blck_size(ty: u32) -> u64 {
    type_block(ty).0
}
pub fn type_size(ty: u32) -> i64 {
    type_block(ty).1 as i64
}
pub fn row_size(ty: u32, ne0: i64) -> i64 {
    (ne0 / blck_size(ty) as i64) * type_size(ty)
}

// ---------------------------------------------------------------- 小工具

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Fastdiv {
    pub mp: u32,
    pub l: u32,
}

fn init_fastdiv(d: u32) -> Fastdiv {
    let mut r = Fastdiv::default();
    if d == 0 {
        return r;
    }
    while r.l < 32 && (1u32 << r.l) < d {
        r.l += 1;
    }
    r.mp = (((1u64 << 32) * ((1u64 << r.l) - d as u64)) / d as u64 + 1) as u32;
    r
}

fn round_up(n: u64, m: u64) -> u64 {
    m * ((n + m - 1) / m)
}
fn align_down(v: u64, a: u64) -> u64 {
    (v / a) * a
}

// 会话口径
const N_HVX: u32 = 6;
const N_HMX: u32 = 1;
const MDEV: u32 = 1;
fn vtcm_usable() -> u64 {
    ((8u64 << 20) - 128) & !127u64
}

// ---------------------------------------------------------------- 输出打包

/// 全零构造（padding 字节也要确定，pack 是整块 memcpy）
fn zeroed<T>() -> T {
    unsafe { core::mem::zeroed() }
}

/// 把 `#[repr(C)]` 的 kp 结构按字节拷进 32×i32 槽（与 skel 的 kernel_params blob 同构）。
/// 注意：结构体必须用 `zeroed()` 建，别用字面量（padding 字节不确定）。
fn pack<T>(v: &T) -> [i32; HTP_OP_MAX_KERN_PARAMS] {
    let mut buf = [0u8; 128];
    let n = core::mem::size_of::<T>();
    assert!(n <= 128);
    unsafe {
        core::ptr::copy_nonoverlapping(v as *const T as *const u8, buf.as_mut_ptr(), n);
    }
    let mut out = [0i32; HTP_OP_MAX_KERN_PARAMS];
    for i in 0..HTP_OP_MAX_KERN_PARAMS {
        out[i] = i32::from_le_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap());
    }
    out
}

// ---------------------------------------------------------------- unary

#[repr(C)]
#[derive(Default)]
struct UnaryKp {
    n_hvx: u32,
    col_tile: u32,
    block: u32,
    flags: u32,
    vtcm_size: u32,
    tiles_per_row: u32,
    glu_op: u32,
    in_scale: f32,
    in_bias: f32,
    out_scale: f32,
    out_bias: f32,
    div_ne01: Fastdiv,
    div_ne02: Fastdiv,
    div_ne012: Fastdiv,
}

const U_BCAST_SRC1: u32 = 1 << 0;
const U_SRC0_CONTIG: u32 = 1 << 1;
const U_SRC1_CONTIG: u32 = 1 << 2;
const U_SRC0_SLICE_DMA: u32 = 1 << 3;
const U_SRC2_CONTIG: u32 = 1 << 5;
const U_SRC2_SLICE_DMA: u32 = 1 << 6;

fn is_unary_op(op: u32) -> bool {
    matches!(
        op,
        HTP_OP_CLAMP
            | HTP_OP_LEAKY_RELU
            | HTP_OP_NORM
            | HTP_OP_RMS_NORM
            | HTP_OP_RMS_NORM_MUL
            | HTP_OP_RMS_NORM_MUL_ADD
            | HTP_OP_RMS_NORM_MUL_GLU
            | HTP_OP_SCALE
            | HTP_OP_SQR
            | HTP_OP_SQRT
            | HTP_OP_UNARY_NEG
            | HTP_OP_UNARY_EXP
            | HTP_OP_UNARY_SIGMOID
            | HTP_OP_UNARY_SILU
            | HTP_OP_UNARY_GELU
            | HTP_OP_UNARY_GELU_QUICK
            | HTP_OP_UNARY_GELU_ERF
            | HTP_OP_UNARY_SOFTPLUS
            | HTP_OP_UNARY_TANH
            | HTP_OP_UNARY_ABS
            | HTP_OP_UNARY_LOG
            | HTP_OP_UNARY_RELU
            | HTP_OP_UNARY_STEP
            | HTP_OP_UNARY_CEIL
            | HTP_OP_UNARY_SGN
            | HTP_OP_L2_NORM
            | HTP_OP_TRI
            | HTP_OP_HADAMARD
    )
}

fn is_rms_norm(op: u32) -> bool {
    matches!(
        op,
        HTP_OP_RMS_NORM | HTP_OP_RMS_NORM_MUL | HTP_OP_RMS_NORM_MUL_ADD | HTP_OP_RMS_NORM_MUL_GLU
    )
}

fn has_src1_mul(op: u32) -> bool {
    matches!(op, HTP_OP_RMS_NORM_MUL | HTP_OP_RMS_NORM_MUL_ADD | HTP_OP_RMS_NORM_MUL_GLU)
}
fn has_src2(op: u32) -> bool {
    matches!(op, HTP_OP_RMS_NORM_MUL_ADD | HTP_OP_RMS_NORM_MUL_GLU)
}

/// htp_unary_vtcm_layout_build 的 total_bytes
#[allow(clippy::too_many_arguments)]
fn unary_layout_total(
    op: u32,
    src0_data_row_size: u64,
    dst_data_row_size: u64,
    src1_data_row_size: u64,
    src2_data_row_size: u64,
    src0_elem_size: u64,
    dst_elem_size: u64,
    src1_elem_size: u64,
    src2_elem_size: u64,
    col_tile: u32,
    block: u32,
    broadcast_src1: bool,
    src1_nrows: u32,
    n_hvx: u32,
) -> u64 {
    let s1m = has_src1_mul(op);
    let s2 = has_src2(op);

    let src0_rsa = round_up(src0_data_row_size, 128);
    let dst_rsa = round_up(dst_data_row_size, 128);
    let src1_rsa = if s1m { round_up(src1_data_row_size, 128) } else { 0 };
    let src2_rsa = if s2 { round_up(src2_data_row_size, 128) } else { 0 };

    let (src0_bytes, dst_bytes, src1_bytes, src2_bytes);
    if col_tile > 0 {
        src0_bytes = col_tile as u64 * src0_elem_size * 2;
        dst_bytes = col_tile as u64 * dst_elem_size * 2;
        src1_bytes = if s1m { col_tile as u64 * src1_elem_size * 2 } else { 0 };
        src2_bytes = if s2 { col_tile as u64 * src2_elem_size * 2 } else { 0 };
    } else {
        src0_bytes = src0_rsa * block as u64 * 2;
        src2_bytes = if s2 { src2_rsa * block as u64 * 2 } else { 0 };
        dst_bytes = dst_rsa * block as u64 * 2;
        src1_bytes = if s1m {
            if broadcast_src1 {
                src1_rsa * src1_nrows as u64
            } else {
                src1_rsa * block as u64 * 2
            }
        } else {
            0
        };
    }

    let mut off = 0u64;
    off += src0_bytes * n_hvx as u64;
    if src1_bytes > 0 {
        off += src1_bytes * n_hvx as u64;
    }
    if src2_bytes > 0 {
        off += src2_bytes * n_hvx as u64;
    }
    off += dst_bytes * n_hvx as u64;
    off
}

/// htp_unary_solve_layout 的 (total_bytes, col_tile, vtcm_row_per_hvx)
#[allow(clippy::too_many_arguments)]
fn unary_solve_layout(
    op: u32,
    ne00: u32,
    ne10: u32,
    ne11: u32,
    max_block: u32,
    broadcast_src1: bool,
    src1_nrows: u32,
    n_hvx: u32,
    vtcm_size: u64,
    src0_elem_size: u64,
    dst_elem_size: u64,
    src1_elem_size: u64,
    src2_elem_size: u64,
) -> (u64, u32, u32) {
    let s1m = has_src1_mul(op);
    let s2 = has_src2(op);

    let eff_dst_elem_size = if op == HTP_OP_HADAMARD { 4u64 } else { dst_elem_size };
    let src0_data_row_size = ne00 as u64 * src0_elem_size;
    let dst_data_row_size = ne10 as u64 * eff_dst_elem_size;
    let src1_data_row_size = if s1m { ne11 as u64 * src1_elem_size } else { 0 };
    let src2_data_row_size = if s2 { ne00 as u64 * src2_elem_size } else { 0 };

    let src0_rsa = round_up(src0_data_row_size, 128);
    let dst_rsa = round_up(dst_data_row_size, 128);
    let src1_rsa = if s1m { round_up(src1_data_row_size, 128) } else { 0 };
    let src2_rsa = if s2 { round_up(src2_data_row_size, 128) } else { 0 };

    let mut vtcm_size_per_row;
    let mut vtcm_row_per_hvx: u64;
    if s2 {
        let src1_vtcm_total = n_hvx as u64 * src1_rsa * src1_nrows as u64;
        let available = vtcm_size.saturating_sub(src1_vtcm_total);
        vtcm_size_per_row = 2 * (src0_rsa + src2_rsa + dst_rsa);
        vtcm_row_per_hvx = available / (n_hvx as u64 * vtcm_size_per_row);
    } else if op == HTP_OP_RMS_NORM_MUL {
        if broadcast_src1 {
            let src1_vtcm_total = n_hvx as u64 * src1_rsa * src1_nrows as u64;
            let available = if vtcm_size > src1_vtcm_total { vtcm_size - src1_vtcm_total } else { 0 };
            vtcm_size_per_row = 2 * (src0_rsa + dst_rsa);
            vtcm_row_per_hvx = available / (n_hvx as u64 * vtcm_size_per_row);
        } else {
            vtcm_size_per_row = 2 * (src0_rsa + dst_rsa + src1_rsa);
            vtcm_row_per_hvx = vtcm_size / (n_hvx as u64 * vtcm_size_per_row);
        }
    } else {
        vtcm_size_per_row = 2 * (src0_rsa + dst_rsa);
        vtcm_row_per_hvx = vtcm_size / (n_hvx as u64 * vtcm_size_per_row);
    }
    let _ = &mut vtcm_size_per_row;

    if max_block > 0 && vtcm_row_per_hvx > max_block as u64 {
        vtcm_row_per_hvx = max_block as u64;
    }

    let is_reduction = op == HTP_OP_NORM || is_rms_norm(op) || op == HTP_OP_L2_NORM || op == HTP_OP_HADAMARD;
    let mut col_tile = 0u32;
    if vtcm_row_per_hvx == 0 && (!is_reduction || is_rms_norm(op)) {
        let per_hvx_budget = vtcm_size / n_hvx as u64;
        let tile_elem_bytes = 2 * (src0_elem_size
            + eff_dst_elem_size
            + if s1m { src1_elem_size } else { 0 }
            + if s2 { src2_elem_size } else { 0 });
        col_tile = align_down(per_hvx_budget / tile_elem_bytes, 64) as u32;
    }

    let block = if col_tile != 0 { 0 } else { vtcm_row_per_hvx as u32 };
    let total = unary_layout_total(
        op,
        src0_data_row_size,
        dst_data_row_size,
        src1_data_row_size,
        src2_data_row_size,
        src0_elem_size,
        eff_dst_elem_size,
        src1_elem_size,
        src2_elem_size,
        col_tile,
        block,
        broadcast_src1,
        src1_nrows,
        n_hvx,
    );
    (total, col_tile, vtcm_row_per_hvx as u32)
}

fn solve_unary(op: &Op) -> Option<[i32; HTP_OP_MAX_KERN_PARAMS]> {
    let opc = op.opcode;
    if !is_unary_op(opc) {
        return None;
    }
    let src0 = op.src.first().copied();
    let src1 = op.src.get(1).copied();
    let src2 = op.src.get(2).copied();
    let dst = op.dst;
    let src0 = src0?;

    let f32_or_f16 = |t: u32| t == HTP_TYPE_F32 || t == HTP_TYPE_F16;

    if opc == HTP_OP_HADAMARD {
        let n = src0.ne[0];
        if n < 32 || (n & (n - 1)) != 0 {
            return None;
        }
        let s0 = op.src.first().copied();
        if s0.map(|t| t.ty) != Some(HTP_TYPE_F32) || dst.ty != HTP_TYPE_F32 || !f32_or_f16(src0.ty) {
            return None;
        }
    } else if is_rms_norm(opc) {
        if !f32_or_f16(src0.ty) || !f32_or_f16(dst.ty) {
            return None;
        }
        if matches!(opc, HTP_OP_RMS_NORM_MUL | HTP_OP_RMS_NORM_MUL_ADD | HTP_OP_RMS_NORM_MUL_GLU) {
            let s1 = src1?;
            if !f32_or_f16(s1.ty) || !s1.is_contiguous_rows() || s1.ne[0] != src0.ne[0] {
                return None;
            }
        }
        if matches!(opc, HTP_OP_RMS_NORM_MUL_ADD | HTP_OP_RMS_NORM_MUL_GLU) {
            let s2 = src2?;
            if !f32_or_f16(s2.ty) || !s2.is_contiguous_rows() || !src0.same_shape(s2) {
                return None;
            }
        }
    } else {
        if !f32_or_f16(src0.ty) || dst.ty != src0.ty {
            return None;
        }
        if opc == HTP_OP_TRI && (src0.ty != HTP_TYPE_F32 || !src0.is_contiguous()) {
            return None;
        }
        if src0.ty == HTP_TYPE_F16 {
            match opc {
                HTP_OP_NORM
                | HTP_OP_L2_NORM
                | HTP_OP_SCALE
                | HTP_OP_CLAMP
                | HTP_OP_LEAKY_RELU
                | HTP_OP_SQR
                | HTP_OP_SQRT
                | HTP_OP_UNARY_NEG
                | HTP_OP_UNARY_EXP
                | HTP_OP_UNARY_SIGMOID
                | HTP_OP_UNARY_SILU
                | HTP_OP_UNARY_GELU
                | HTP_OP_UNARY_GELU_QUICK
                | HTP_OP_UNARY_GELU_ERF
                | HTP_OP_UNARY_SOFTPLUS
                | HTP_OP_UNARY_TANH
                | HTP_OP_UNARY_LOG
                | HTP_OP_UNARY_ABS
                | HTP_OP_UNARY_RELU
                | HTP_OP_UNARY_STEP
                | HTP_OP_UNARY_CEIL
                | HTP_OP_UNARY_SGN => {}
                _ => return None,
            }
        }
    }

    if !src0.is_contiguous_rows() || !dst.is_contiguous() || !src0.same_shape(dst) {
        return None;
    }

    let src0_elem = type_size(src0.ty) as u64;
    let dst_elem = type_size(dst.ty) as u64;
    let dst_data_row_size = dst.ne[0] as u64 * dst_elem;

    let src0_nrows = src0.nrows() as u32;
    let nrows_per_mdev = if src0_nrows < MDEV { src0_nrows } else { src0_nrows.div_ceil(MDEV) };
    let n_hvx = N_HVX.min(nrows_per_mdev.max(1));
    let vtcm_size = vtcm_usable();

    let s1m = has_src1_mul(opc);
    let s2 = has_src2(opc);
    let is_row_bcast = s1m && src1.map(|t| t.is_vector()).unwrap_or(false);
    let mut broadcast_src1 = false;
    if opc == HTP_OP_RMS_NORM_MUL {
        let s1 = src1?;
        let is_dim1_bcast = s1.ne[1] == src0.ne[1] && s1.is_matrix() && !src0.is_matrix();
        if !is_row_bcast && !is_dim1_bcast && !src0.same_shape(s1) {
            return None;
        }
        broadcast_src1 = is_row_bcast || is_dim1_bcast;
    } else if s2 {
        let s1 = src1?;
        if !is_row_bcast && !(s1.ne[1] == src0.ne[1] && s1.is_matrix()) {
            return None;
        }
        broadcast_src1 = true;
    }
    let src1_nrows = if broadcast_src1 { src1.map(|t| t.ne[1] as u32).unwrap_or(0) } else { 0 };

    let mut kp = UnaryKp { n_hvx, ..Default::default() };
    if broadcast_src1 {
        kp.flags |= U_BCAST_SRC1;
    }

    let src1_elem = if s1m { type_size(src1.map(|t| t.ty).unwrap_or(HTP_TYPE_F32)) as u64 } else { 4 };
    let src2_elem = if s2 { type_size(src2.map(|t| t.ty).unwrap_or(HTP_TYPE_F32)) as u64 } else { 4 };
    let src0_data_row_size = src0.ne[0] as u64 * src0_elem;
    let src2_data_row_size = if s2 { src2.map(|t| t.ne[0]).unwrap_or(0) as u64 * src2_elem } else { 0 };
    let ne01 = src0.ne[1] as u32;

    let is_slice_dma = |t: &T, row_bytes: u64, is_contig: bool| {
        !is_contig
            && (t.ne[1] > 1 && t.ne[2] > 1 && t.is_3d() && t.is_contiguous_to_2() && (row_bytes & 127) == 0)
    };
    let src0_contig = src0.is_contiguous_1();
    let src1_contig = if s1m && !broadcast_src1 { src1.map(|t| t.is_contiguous_1()).unwrap_or(true) } else { true };
    let src2_contig = if s2 { src2.map(|t| t.is_contiguous_1()).unwrap_or(true) } else { true };
    let src0_slice_dma = (!s1m || broadcast_src1) && is_slice_dma(src0, src0_data_row_size, src0_contig);
    let src2_slice_dma = s2 && src2.map(|t| is_slice_dma(t, src2_data_row_size, src2_contig)).unwrap_or(false);
    let all_contig = src0_contig && src1_contig && src2_contig;
    let block_slice_dma =
        !all_contig && (src0_contig || src0_slice_dma) && src1_contig && (src2_contig || src2_slice_dma);

    let src0_nrows_per_hvx = nrows_per_mdev.div_ceil(n_hvx);
    let min_block_rows = (2048u64 / dst_data_row_size).max(1) as u32;
    let mut max_block = if all_contig || block_slice_dma { src0_nrows } else { ne01 };
    if src0_nrows_per_hvx >= 2 * min_block_rows {
        max_block = max_block.min(min_block_rows.max(src0_nrows_per_hvx / 4));
    }
    if block_slice_dma && max_block > ne01 {
        max_block = (max_block / ne01) * ne01;
    }

    if src0_contig {
        kp.flags |= U_SRC0_CONTIG;
    }
    if src1_contig {
        kp.flags |= U_SRC1_CONTIG;
    }
    if src2_contig {
        kp.flags |= U_SRC2_CONTIG;
    }
    if src0_slice_dma {
        kp.flags |= U_SRC0_SLICE_DMA;
    }
    if src2_slice_dma {
        kp.flags |= U_SRC2_SLICE_DMA;
    }
    let _ = src2_data_row_size;

    let (total, col_tile, vtcm_row_per_hvx) = unary_solve_layout(
        opc,
        src0.ne[0] as u32,
        dst.ne[0] as u32,
        src1.map(|t| t.ne[0]).unwrap_or(0) as u32,
        max_block,
        broadcast_src1,
        src1_nrows,
        n_hvx,
        vtcm_size,
        src0_elem,
        dst_elem,
        src1_elem,
        src2_elem,
    );

    kp.col_tile = col_tile;
    kp.vtcm_size = total as u32;
    kp.block = if col_tile != 0 { 0 } else { vtcm_row_per_hvx };
    kp.tiles_per_row = if col_tile > 0 { (src0.ne[0] as u32).div_ceil(col_tile) } else { 1 };
    kp.div_ne01 = init_fastdiv(src0.ne[1] as u32);
    kp.div_ne02 = init_fastdiv(src0.ne[2] as u32);
    kp.div_ne012 = init_fastdiv((src0.ne[1] * src0.ne[2]) as u32);

    if opc == HTP_OP_RMS_NORM_MUL_GLU && col_tile > 0 {
        return None;
    }
    if !((col_tile > 0 || vtcm_row_per_hvx > 0) && total <= vtcm_size) {
        return None;
    }
    Some(pack(&kp))
}

// ---------------------------------------------------------------- glu

#[repr(C)]
#[derive(Default)]
struct GluKp {
    n_hvx: u32,
    vtcm_row_per_hvx: u32,
    vtcm_size: u32,
}

fn is_glu_op(op: u32) -> bool {
    matches!(
        op,
        HTP_OP_GLU_SWIGLU
            | HTP_OP_GLU_SWIGLU_OAI
            | HTP_OP_GLU_SWIGLU_CLAMP
            | HTP_OP_GLU_GEGLU
            | HTP_OP_GLU_GEGLU_QUICK
            | HTP_OP_GLU_GEGLU_ERF
            | HTP_OP_GLU_REGLU
            | HTP_OP_GLU_SIGMOID
    )
}

fn solve_glu(op: &Op) -> Option<[i32; HTP_OP_MAX_KERN_PARAMS]> {
    let opc = op.opcode;
    if !is_glu_op(opc) {
        return None;
    }
    let src0 = op.src.first().copied()?;
    let src1 = op.src.get(1).copied();
    let dst = op.dst;
    let f32_or_f16 = |t: u32| t == HTP_TYPE_F32 || t == HTP_TYPE_F16;

    if !f32_or_f16(src0.ty) || dst.ty != src0.ty {
        return None;
    }
    if matches!(opc, HTP_OP_GLU_GEGLU_QUICK | HTP_OP_GLU_GEGLU_ERF) && src0.ty != HTP_TYPE_F32 {
        return None;
    }
    let elem_size = type_size(src0.ty);
    let is_valid_src = |t: &T| {
        t.is_contiguous_1()
            && t.nb[0] == elem_size
            && (t.ne[1] <= 1 || t.nb[1] >= t.ne[0] * elem_size)
    };
    if !is_valid_src(src0) || !dst.is_contiguous() {
        return None;
    }
    if let Some(s1) = src1 {
        if s1.ty != src0.ty || !src0.same_shape(s1) || !is_valid_src(s1) {
            return None;
        }
    }

    let dst_row_size = dst.ne[0] as u64 * elem_size as u64;
    let src0_nrows = src0.nrows() as u32;
    let nrows_per_mdev = if src0_nrows < MDEV { src0_nrows } else { src0_nrows.div_ceil(MDEV) };
    let n_hvx = N_HVX.min(nrows_per_mdev.max(1));
    let vtcm_size = vtcm_usable();

    let row_size_aligned = round_up(dst_row_size, 128);
    let mut vtcm_row_per_hvx = (vtcm_size / (n_hvx as u64 * 3 * row_size_aligned)) as u32;
    vtcm_row_per_hvx &= !1u32;
    if vtcm_row_per_hvx < 2 {
        return None;
    }
    let src0_nrows_per_hvx = nrows_per_mdev.div_ceil(n_hvx);
    if src0_nrows_per_hvx >= 2 && vtcm_row_per_hvx > src0_nrows_per_hvx {
        let target_rpt = if src0_nrows_per_hvx >= 4 { (src0_nrows_per_hvx / 2) & !1u32 } else { 2 };
        vtcm_row_per_hvx = 2u32.max(vtcm_row_per_hvx.min(target_rpt));
    }

    // htp_glu_vtcm_layout_build
    let block = vtcm_row_per_hvx >> 1;
    let rpt = 2 * block;
    let per_hvx = 2 * block as u64 * row_size_aligned;
    let total = per_hvx * n_hvx as u64 * 3;

    let kp = GluKp { n_hvx, vtcm_row_per_hvx: rpt, vtcm_size: total as u32 };
    Some(pack(&kp))
}


// ---------------------------------------------------------------- 张量行/瓦片尺寸（skel 侧口径）

pub fn htp_row_bytes(ty: u32, ne00: u32) -> u64 {
    match ty {
        0 => ne00 as u64 * 4,                       // F32
        1 | 30 => ne00 as u64 * 2,                  // F16 / BF16
        43 => ne00 as u64,                          // F8_E4M3
        8 => (ne00 / 32) as u64 * 34,               // Q8_0
        2 | 20 => (ne00 / 32) as u64 * 18,          // Q4_0 / IQ4_NL
        3 => (ne00 / 32) as u64 * 20,               // Q4_1
        6 => (ne00 / 32) as u64 * 22,               // Q5_0
        7 => (ne00 / 32) as u64 * 24,               // Q5_1
        39 => (ne00 / 32) as u64 * 17,              // MXFP4
        40 => (ne00 / 64) as u64 * 36,              // NVFP4
        16 => (ne00 / 256) as u64 * 66,             // IQ2_XXS
        10 => (ne00 / 256) as u64 * 84,             // Q2_K
        42 => (ne00 / 64) as u64 * 18,              // Q2_0
        11 => (ne00 / 256) as u64 * 110,            // Q3_K
        12 => (ne00 / 256) as u64 * 144,            // Q4_K
        13 => (ne00 / 256) as u64 * 176,            // Q5_K
        14 => (ne00 / 256) as u64 * 210,            // Q6_K
        23 => (ne00 / 256) as u64 * 136,            // IQ4_XS
        41 => (ne00 / 128) as u64 * 18,             // Q1_0
        26 => ne00 as u64 * 4,                      // I32
        27 => ne00 as u64 * 8,                      // I64
        _ => 0,
    }
}

fn htp_tile_k(ty: u32) -> u32 {
    match ty {
        41 => 128, // Q1_0
        42 => 64,  // Q2_0
        _ => 32,
    }
}

fn htp_tile_size(ty: u32) -> u64 {
    match ty {
        2 => 576,
        20 | 23 => 576,
        3 => 640,
        6 => 704,
        7 => 768,
        12 => 640,
        8 => 1088,
        13 => 768,
        14 => 896,
        11 => 512,
        10 => 336,
        41 => 576,
        42 => 576,
        39 => 544,
        40 => 576,
        16 => 264,
        1 => 2048,
        43 => 1024,
        _ => 0,
    }
}

fn htp_tile_padded_size(ty: u32) -> u64 {
    let scratch = if ty == 16 { 256u64 } else { 0 };
    (htp_tile_size(ty) + scratch + 127) & !127u64
}

// ---------------------------------------------------------------- get_rows

const GET_ROWS_SAMETYPE: u8 = 0;
const GET_ROWS_TILED: u8 = 1;
const GET_ROWS_FLAT: u8 = 2;

#[repr(C)]
#[derive(Default)]
struct GetRowsKp {
    kernel_type: u8,
    n_hvx: u32,
    total_tasks: u32,
    vtcm_size: u32,
    div_ne10: Fastdiv,
    div_ne10_ne11: Fastdiv,
    div_ne02: Fastdiv,
    div_ne03: Fastdiv,
}

fn get_rows_layout_total(kernel_type: u8, src0_type: u32, dst_type: u32, ne00: u32, n_hvx: u32) -> u64 {
    let mut src0_bytes_per_hvx = 0u64;
    let mut dst_bytes_per_hvx = 0u64;
    if kernel_type != GET_ROWS_SAMETYPE {
        let src0_row_size = if kernel_type == GET_ROWS_TILED {
            let tile_stride = htp_tile_padded_size(src0_type);
            let n_k_tiles = ne00 / htp_tile_k(src0_type);
            if n_k_tiles > 0 { n_k_tiles as u64 * tile_stride } else { tile_stride }
        } else {
            htp_row_bytes(src0_type, ne00)
        };
        let direct_f16_spad = (kernel_type == GET_ROWS_TILED && src0_type == HTP_TYPE_F16 && dst_type == HTP_TYPE_F16)
            || (kernel_type == GET_ROWS_FLAT && src0_type == HTP_TYPE_F32 && dst_type == HTP_TYPE_F16);
        let dst_spad_row_size = htp_row_bytes(if direct_f16_spad { dst_type } else { HTP_TYPE_F32 }, ne00);
        let src0_half = (src0_row_size + 255) & !255u64;
        let dst_half = (dst_spad_row_size + 255) & !255u64;
        src0_bytes_per_hvx = 2 * src0_half;
        dst_bytes_per_hvx = 2 * dst_half;
    }
    src0_bytes_per_hvx * n_hvx as u64 + dst_bytes_per_hvx * n_hvx as u64
}

fn solve_get_rows(op: &Op) -> Option<[i32; HTP_OP_MAX_KERN_PARAMS]> {
    let src0 = op.src.first().copied()?;
    let src1 = op.src.get(1).copied()?;
    let dst = op.dst;
    let ty = src0.ty;
    // F32/F16/BF16/I32/Q1_0/Q2_0/Q4_0/Q8_0/Q4_K/Q5_K/Q6_K
    if !matches!(ty, 0 | 1 | 30 | 26 | 41 | 42 | 2 | 8 | 12 | 13 | 14 | 20 | 23) {
        return None;
    }
    if !src0.is_contiguous_rows() || !src1.is_contiguous_rows() || !dst.is_contiguous_rows() {
        return None;
    }
    if src1.ty != HTP_TYPE_I32 && src1.ty != HTP_TYPE_I64 {
        return None;
    }
    let tiled = (src0.flags & HTP_TENSOR_TILED) != 0;
    if ty == HTP_TYPE_I32 {
        if dst.ty != HTP_TYPE_I32 || tiled {
            return None;
        }
    } else if dst.ty != HTP_TYPE_F32 && dst.ty != HTP_TYPE_F16 {
        return None;
    }

    let ne00 = src0.ne[0] as u32;
    let ne02 = src0.ne[2] as u32;
    let ne03 = src0.ne[3] as u32;
    let ne10 = src1.ne[0] as u32;
    let ne11 = src1.ne[1] as u32;
    let ne12 = src1.ne[2] as u32;
    let nr = ne10 * ne11 * ne12;
    let wtype = if tiled && (ty == HTP_TYPE_F32 || ty == HTP_TYPE_BF16) { HTP_TYPE_F16 } else { ty };

    let mut kp: GetRowsKp = zeroed();
    kp.kernel_type = if tiled {
        GET_ROWS_TILED
    } else if ty == dst.ty {
        GET_ROWS_SAMETYPE
    } else {
        GET_ROWS_FLAT
    };

    let total_tasks = nr;
    let min_tasks_per_hvx = (128 + dst.nb[1] - 1).max(0) as u64;
    let min_tasks_per_hvx = if dst.nb[1] == 0 { 1 } else { min_tasks_per_hvx / dst.nb[1] as u64 };
    let min_tasks_per_hvx = min_tasks_per_hvx.max(1) as u32;
    let max_hvx = (total_tasks / min_tasks_per_hvx).max(1);
    let vtcm_size = vtcm_usable();

    let mut n_hvx = N_HVX.min(max_hvx);
    let mut layout_total = 0u64;
    while n_hvx > 0 {
        layout_total = get_rows_layout_total(kp.kernel_type, wtype, dst.ty, ne00, n_hvx);
        if layout_total <= vtcm_size {
            break;
        }
        n_hvx -= 1;
    }
    kp.n_hvx = n_hvx;
    if n_hvx == 0 && total_tasks > 0 {
        layout_total = get_rows_layout_total(kp.kernel_type, wtype, dst.ty, ne00, 1);
    }
    kp.vtcm_size = if total_tasks == 0 { 0 } else { layout_total as u32 };
    kp.total_tasks = total_tasks;
    kp.div_ne10 = if ne10 > 0 { init_fastdiv(ne10) } else { Fastdiv::default() };
    kp.div_ne10_ne11 = if ne10 * ne11 > 0 { init_fastdiv(ne10 * ne11) } else { Fastdiv::default() };
    kp.div_ne02 = if ne02 > 0 { init_fastdiv(ne02) } else { Fastdiv::default() };
    kp.div_ne03 = if ne03 > 0 { init_fastdiv(ne03) } else { Fastdiv::default() };

    if total_tasks == 0 {
        return Some(pack(&kp));
    }
    if !(kp.n_hvx > 0 && kp.vtcm_size as u64 <= vtcm_size) {
        return None;
    }
    Some(pack(&kp))
}

// ---------------------------------------------------------------- set_rows

#[repr(C)]
#[derive(Default)]
struct SetRowsKp {
    n_hvx: u32,
    total_tasks: u32,
    vtcm_size: u32,
}

fn solve_set_rows(op: &Op) -> Option<[i32; HTP_OP_MAX_KERN_PARAMS]> {
    let src0 = op.src.first().copied()?;
    let src1 = op.src.get(1).copied()?;
    let dst = op.src.get(2).copied().unwrap_or(op.dst);

    if dst.ty == HTP_TYPE_Q8_0 && src0.ne[0] < 32 {
        return None;
    }
    if src0.ty != HTP_TYPE_F32 && src0.ty != HTP_TYPE_F16 {
        return None;
    }
    if src1.ty != HTP_TYPE_I32 && src1.ty != HTP_TYPE_I64 {
        return None;
    }
    if !matches!(dst.ty, HTP_TYPE_F32 | HTP_TYPE_F16 | HTP_TYPE_Q8_0) {
        return None;
    }
    let nr = src0.ne[1] as u32;
    let n_hvx = N_HVX.min(nr);

    let src0_rsa = (htp_row_bytes(src0.ty, src0.ne[0] as u32) + 255) & !255u64;
    let dst_rsa = (htp_row_bytes(dst.ty, src0.ne[0] as u32) + 255) & !255u64;
    let total = (src0_rsa * 2 + dst_rsa * 2) * n_hvx as u64;

    let kp = SetRowsKp { n_hvx, total_tasks: nr, vtcm_size: total as u32 };
    if total > vtcm_usable() {
        return None;
    }
    Some(pack(&kp))
}

// ---------------------------------------------------------------- rope

const ROPE_SPAD_NROWS: u64 = 8 * 4;
const ROPE_NORMAL: i32 = 0;
const ROPE_NEOX: i32 = 2;
const ROPE_MROPE: i32 = 8;
const ROPE_VISION: i32 = 24;
const ROPE_IMROPE: i32 = 40;

#[repr(C)]
#[derive(Default)]
struct RopeKp {
    n_hvx: u32,
    vtcm_size: u32,
    theta_scale: f32,
    theta_scale_32: f32,
    corr_dims: [f32; 2],
    div_ne2_ne1: Fastdiv,
    div_ne1: Fastdiv,
}

fn solve_rope(op: &Op) -> Option<[i32; HTP_OP_MAX_KERN_PARAMS]> {
    let src0 = op.src.first().copied()?;
    let src1 = op.src.get(1).copied()?;
    let src2 = op.src.get(2).copied();
    let dst = op.dst;
    let p = &op.params;

    if p[3] != 0 {
        return None; // ggml_rope_get_truncate
    }
    if !src0.same_shape(dst) {
        return None;
    }
    let is_f32 = src0.ty == HTP_TYPE_F32 && dst.ty == HTP_TYPE_F32;
    let is_f16 = src0.ty == HTP_TYPE_F16 && dst.ty == HTP_TYPE_F16;
    if (!is_f32 && !is_f16) || src1.ty != HTP_TYPE_I32 {
        return None;
    }
    if src0.ne[0] <= 0 {
        return None;
    }
    let src0_nrows = src0.nrows();
    if src0_nrows == 0 {
        return None;
    }
    let n_dims = p[1];
    let mode = p[2];
    let n_offs = p[15];
    if n_dims < 0 || n_dims % 2 != 0 {
        return None;
    }
    if n_offs < 0 || n_offs % 32 != 0 || (n_offs + n_dims) as i64 > src0.ne[0] {
        return None;
    }
    let freq_base = f32::from_le_bytes(p[5].to_le_bytes());
    if freq_base < 0.0 {
        return None;
    }
    if !matches!(mode, ROPE_NORMAL | ROPE_NEOX | ROPE_MROPE | ROPE_VISION | ROPE_IMROPE) {
        return None;
    }
    let is_mrope = (mode & ROPE_MROPE) != 0;
    if mode == ROPE_VISION && (n_dims != (src0.ne[0] / 2) as i32 || n_offs != 0) {
        return None;
    }
    if is_mrope {
        let sections = [p[11], p[12], p[13]];
        if sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0 {
            return None;
        }
    }
    let min_pos_len = if is_mrope || mode == ROPE_VISION { src0.ne[2] * 4 } else { src0.ne[2] };
    if src1.ne[0] < min_pos_len || !src1.is_contiguous() {
        return None;
    }
    if let Some(s2) = src2 {
        if s2.ty != HTP_TYPE_F32 || !s2.is_contiguous() || s2.ne[0] < (n_dims / 2) as i64 {
            return None;
        }
    }
    let elem_size = if is_f16 { 2u64 } else { 4u64 };
    if src0.nb[0] != elem_size as i64
        || dst.nb[0] != elem_size as i64
        || src0.nb[1] < src0.ne[0] * elem_size as i64
        || dst.nb[1] < dst.ne[0] * elem_size as i64
    {
        return None;
    }

    let n_hvx = N_HVX.min(src0_nrows as u32);
    let n_freq_factors = src2.map(|t| t.ne[0] as u32).unwrap_or(0);

    let ne00 = src0.ne[0] as u32;
    let row_size = ne00 as u64 * elem_size;
    let row_size_aligned = round_up(row_size, 128);
    let theta_cache = round_up(ne00 as u64 * 4, 256);
    let freq_factors_aligned = round_up(n_freq_factors as u64 * 4, 256);
    let bytes_per_hvx = theta_cache + ROPE_SPAD_NROWS * row_size_aligned;
    let mut total = bytes_per_hvx * n_hvx as u64;
    if n_freq_factors > 0 {
        total += freq_factors_aligned;
    }
    if total > vtcm_usable() {
        return None;
    }

    let n_ctx_orig = p[4];
    let beta_fast = f32::from_le_bytes(p[9].to_le_bytes());
    let beta_slow = f32::from_le_bytes(p[10].to_le_bytes());

    let mut kp = RopeKp { n_hvx, vtcm_size: total as u32, ..Default::default() };
    if n_dims > 0 {
        kp.theta_scale = freq_base.powf(-2.0 / n_dims as f32);
        kp.theta_scale_32 = freq_base.powf(-64.0 / n_dims as f32);
    } else {
        kp.theta_scale = 0.0;
        kp.theta_scale_32 = 0.0;
    }
    {
        let inv_2log_fb = 1.0f32 / (2.0f32 * freq_base.ln());
        let pi = core::f32::consts::PI;
        let start = ((n_dims as f32) * ((n_ctx_orig as f32) / (beta_fast * 2.0 * pi)).ln() * inv_2log_fb).floor();
        let end = ((n_dims as f32) * ((n_ctx_orig as f32) / (beta_slow * 2.0 * pi)).ln() * inv_2log_fb).ceil();
        kp.corr_dims[0] = 0.0f32.max(start);
        kp.corr_dims[1] = ((n_dims - 1) as f32).min(end);
    }
    kp.div_ne2_ne1 = init_fastdiv((dst.ne[2] * dst.ne[1]) as u32);
    kp.div_ne1 = init_fastdiv(dst.ne[1] as u32);
    Some(pack(&kp))
}


fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

impl T {
    pub fn nelements(&self) -> i64 {
        self.ne[0] * self.ne[1] * self.ne[2] * self.ne[3]
    }
    pub fn is_empty(&self) -> bool {
        self.ne.iter().any(|&x| x == 0)
    }
    pub fn is_transposed(&self) -> bool {
        self.nb[0] > self.nb[1]
    }
    pub fn can_repeat_to(&self, dst: &T) -> bool {
        if self.is_empty() {
            return dst.is_empty();
        }
        dst.ne[0] % self.ne[0] == 0
            && dst.ne[1] % self.ne[1] == 0
            && dst.ne[2] % self.ne[2] == 0
            && dst.ne[3] % self.ne[3] == 0
    }
    pub fn row_size(&self) -> i64 {
        row_size(self.ty, self.ne[0])
    }
}

// ---------------------------------------------------------------- repeat

#[repr(C)]
#[derive(Default)]
struct RepeatKp {
    n_hvx: u32,
    nr0: u32,
    tile_elems: u32,
    dst_reps: u32,
    pipelined: u32,
    vtcm_size: u32,
    div_ne1: Fastdiv,
    div_ne12: Fastdiv,
    div_ne01: Fastdiv,
    div_ne02: Fastdiv,
    div_ne03: Fastdiv,
}

fn repeat_layout_total(src_tile_bytes: u64, dst_tile_bytes: u64, n_bufs: u32, n_hvx: u32) -> u64 {
    let src_buf = round_up(src_tile_bytes, 128);
    let dst_buf = round_up(dst_tile_bytes, 128);
    let src_per_hvx = n_bufs as u64 * src_buf;
    let dst_per_hvx = n_bufs as u64 * dst_buf;
    n_hvx as u64 * src_per_hvx + n_hvx as u64 * dst_per_hvx
}

fn solve_repeat(op: &Op) -> Option<[i32; HTP_OP_MAX_KERN_PARAMS]> {
    let src0 = op.src.first().copied()?;
    let dst = op.dst;
    if (src0.ty != HTP_TYPE_F32 && src0.ty != HTP_TYPE_F16)
        || (dst.ty != src0.ty && !(src0.ty == HTP_TYPE_F32 && dst.ty == HTP_TYPE_F16))
    {
        return None;
    }
    let src_es = type_size(src0.ty) as u64;
    let dst_es = type_size(dst.ty) as u64;
    if !src0.can_repeat_to(dst) || src0.is_transposed() || dst.is_transposed() {
        return None;
    }
    if src0.nb[0] != src_es as i64 || dst.nb[0] != dst_es as i64 {
        return None;
    }

    let ne00 = src0.ne[0] as u32;
    let nr0 = (dst.ne[0] / src0.ne[0]) as u32;
    let total_dst_rows = dst.nrows() as u32;
    let src_row_size = ne00 as u64 * src_es;
    let dst_row_size = dst.ne[0] as u64 * dst_es;
    let min_rows_per_hvx = ((128 + dst_row_size - 1) / dst_row_size).max(1) as u32;
    let max_hvx = (total_dst_rows / min_rows_per_hvx).max(1);
    let orig_n_hvx = N_HVX.min(max_hvx);
    let vtcm_size = vtcm_usable();

    let mut n_hvx = orig_n_hvx;
    let mut tile_elems = ne00;
    let mut dst_reps = nr0;
    let mut pipelined = 1u32;

    let mut total = repeat_layout_total(src_row_size, dst_row_size, 2, n_hvx);
    while total > vtcm_size && n_hvx > 1 {
        n_hvx -= 1;
        total = repeat_layout_total(src_row_size, dst_row_size, 2, n_hvx);
    }
    if total > vtcm_size {
        pipelined = 0;
        n_hvx = orig_n_hvx;
        let dst_unit_bytes = ne00 as u64 * dst_es;
        total = repeat_layout_total(src_row_size, dst_unit_bytes, 1, n_hvx);
        while total > vtcm_size && n_hvx > 1 {
            n_hvx -= 1;
            total = repeat_layout_total(src_row_size, dst_unit_bytes, 1, n_hvx);
        }
        if total <= vtcm_size {
            tile_elems = ne00;
            let per_hvx_budget = vtcm_size / n_hvx as u64;
            let src_buf_bytes = round_up(src_row_size, 128);
            let dst_budget = if per_hvx_budget > src_buf_bytes {
                per_hvx_budget - src_buf_bytes
            } else {
                dst_unit_bytes
            };
            dst_reps = (nr0 as u64).min((dst_budget / dst_unit_bytes).max(1)) as u32;
            total = repeat_layout_total(src_row_size, dst_reps as u64 * dst_unit_bytes, 1, n_hvx);
            while total > vtcm_size && dst_reps > 1 {
                dst_reps = 1u32.max(dst_reps / 2);
                total = repeat_layout_total(src_row_size, dst_reps as u64 * dst_unit_bytes, 1, n_hvx);
            }
        } else {
            dst_reps = 1;
            n_hvx = orig_n_hvx;
            tile_elems = ne00.min(4096);
            if tile_elems > 64 {
                tile_elems = (tile_elems / 64) * 64;
            }
            total = repeat_layout_total(tile_elems as u64 * src_es, tile_elems as u64 * dst_es, 1, n_hvx);
            while total > vtcm_size && tile_elems > 64 {
                tile_elems = 64u32.max(((tile_elems / 2) / 64) * 64);
                total = repeat_layout_total(tile_elems as u64 * src_es, tile_elems as u64 * dst_es, 1, n_hvx);
            }
            while total > vtcm_size && n_hvx > 1 {
                n_hvx -= 1;
                total = repeat_layout_total(tile_elems as u64 * src_es, tile_elems as u64 * dst_es, 1, n_hvx);
            }
        }
    }
    if total > vtcm_size {
        return None;
    }

    let mut kp = RepeatKp {
        n_hvx,
        nr0,
        tile_elems,
        dst_reps,
        pipelined,
        vtcm_size: total as u32,
        ..Default::default()
    };
    kp.div_ne1 = init_fastdiv(dst.ne[1] as u32);
    kp.div_ne12 = init_fastdiv((dst.ne[1] * dst.ne[2]) as u32);
    kp.div_ne01 = init_fastdiv(src0.ne[1] as u32);
    kp.div_ne02 = init_fastdiv(src0.ne[2] as u32);
    kp.div_ne03 = init_fastdiv(src0.ne[3] as u32);
    Some(pack(&kp))
}

// ---------------------------------------------------------------- im2col

const IM2COL_PATCHEMBED_DMA: u8 = 1;
const IM2COL_BLOCKED_DMA: u8 = 2;
const IM2COL_BLOCKED_COPY: u8 = 3;

#[repr(C)]
#[derive(Default)]
struct Im2colKp {
    kernel_type: u8,
    n_hvx: u8,
    vtcm_size: u32,
    src_row_bytes: u32,
    dst_row_bytes: u32,
    owb: u32,
    wb: u32,
    nbpr: u32,
    ic: u32,
    id: u32,
    ih: u32,
    iw: u32,
    kd: u32,
    kh: u32,
    kw: u32,
    od: u32,
    oh: u32,
    ow: u32,
    patch_stride: u32,
    total_rows: u32,
    div_oh: Fastdiv,
    div_od: Fastdiv,
    div_nbpr: Fastdiv,
}

fn im2col_scratch_bytes(kernel_type: u8, patch_stride: u32) -> u32 {
    if kernel_type == IM2COL_BLOCKED_DMA {
        2 * round_up(patch_stride as u64, 32) as u32 * 4
    } else {
        256
    }
}

fn im2col_layout_total(src_row_bytes: u32, dst_row_bytes: u32, n_hvx: u32, scratch: u32) -> u64 {
    let src_per_hvx = 2 * src_row_bytes as u64 + if scratch > 256 { scratch as u64 } else { 256 };
    let dst_per_hvx = 2 * dst_row_bytes as u64;
    src_per_hvx * n_hvx as u64 + dst_per_hvx * n_hvx as u64
}

fn solve_im2col(op: &Op) -> Option<[i32; HTP_OP_MAX_KERN_PARAMS]> {
    let src0 = op.src.first().copied()?;
    let src1 = op.src.get(1).copied()?;
    let dst = op.dst;
    if src1.ty != HTP_TYPE_F32 || (dst.ty != HTP_TYPE_F16 && dst.ty != HTP_TYPE_F32) {
        return None;
    }
    if src1.nb[0] != 4 || !dst.is_contiguous() {
        return None;
    }
    let p = &op.params;
    let (s0, s1, p0, p1, d0, d1) = (p[0], p[1], p[2], p[3], p[4], p[5]);
    let is_2d = p[6] == 1;
    if s0 <= 0 || d0 <= 0 || p0 < 0 {
        return None;
    }
    if is_2d && (s1 <= 0 || d1 <= 0 || p1 < 0) {
        return None;
    }
    let n = if is_2d { src1.ne[3] } else { src1.ne[2] } as u32;
    let ic = if is_2d { src1.ne[2] } else { src1.ne[1] } as u32;
    let ih = if is_2d { src1.ne[1] } else { 1 } as u32;
    let iw = src1.ne[0] as u32;
    let kh = if is_2d { src0.ne[1] } else { 1 } as u32;
    let kw = src0.ne[0] as u32;
    let oh = if is_2d { dst.ne[2] } else { 1 } as u32;
    let ow = dst.ne[1] as u32;
    if kw == 0 || kh == 0 || iw == 0 || ih == 0 || ic == 0 || ow == 0 || oh == 0 || n == 0 {
        return None;
    }
    let patch_stride_64 = ic as u64 * kh as u64 * kw as u64;
    let total_rows_64 = n as u64 * oh as u64;
    if patch_stride_64 > u32::MAX as u64 || total_rows_64 > u32::MAX as u64 {
        return None;
    }
    let patch_stride = patch_stride_64 as u32;
    let total_rows = total_rows_64 as u32;
    if dst.ne[0] as u32 != patch_stride || dst.ne[1] as u32 != ow || (is_2d && dst.ne[2] as u32 != oh) {
        return None;
    }
    let dst_elem = if dst.ty == HTP_TYPE_F16 { 2u64 } else { 4u64 };

    let mut is_patchembed = src1.is_contiguous() && s0 == kw as i32 && p0 == 0 && d0 == 1;
    if is_2d {
        is_patchembed = is_patchembed && s1 == kh as i32 && p1 == 0 && d1 == 1;
    }
    let max_hvx = N_HVX;
    let n_hvx = total_rows.min(max_hvx);
    let vtcm_size = vtcm_usable();

    if is_patchembed {
        let src_row_raw = ic as u64 * kh as u64 * iw as u64 * 4;
        let dst_row_raw = ow as u64 * patch_stride as u64 * dst_elem;
        if src_row_raw <= u32::MAX as u64 && dst_row_raw <= u32::MAX as u64 {
            let src_row_bytes = round_up(src_row_raw, 256) as u32;
            let dst_row_bytes = round_up(dst_row_raw, 256) as u32;
            let total = im2col_layout_total(
                src_row_bytes,
                dst_row_bytes,
                n_hvx,
                im2col_scratch_bytes(IM2COL_PATCHEMBED_DMA, patch_stride),
            );
            if total <= vtcm_size {
                let mut kp: Im2colKp = zeroed();
                kp.kernel_type = IM2COL_PATCHEMBED_DMA;
                kp.n_hvx = n_hvx as u8;
                kp.vtcm_size = total as u32;
                kp.src_row_bytes = src_row_bytes;
                kp.dst_row_bytes = dst_row_bytes;
                kp.owb = ow;
                kp.wb = iw;
                kp.nbpr = 1;
                kp.ic = ic;
                kp.id = 1;
                kp.ih = ih;
                kp.iw = iw;
                kp.kd = 1;
                kp.kh = kh;
                kp.kw = kw;
                kp.od = 1;
                kp.oh = oh;
                kp.ow = ow;
                kp.patch_stride = patch_stride;
                kp.total_rows = total_rows;
                kp.div_oh = init_fastdiv(oh);
                kp.div_od = init_fastdiv(1);
                return Some(pack(&kp));
            }
        }
    }

    let mut owb = if ow < 256 { ow } else { 256 };
    while owb >= 1 {
        let wb = (owb - 1) as u64 * s0 as u64 + (kw as u64 - 1) * d0 as u64 + 1;
        let cont = || owb > 1;
        if wb > u32::MAX as u64 {
            if !cont() {
                break;
            }
            owb -= 1;
            continue;
        }
        let src_row_raw = ic as u64 * kh as u64 * wb * 4;
        let dst_row_raw = owb as u64 * patch_stride as u64 * dst_elem;
        if src_row_raw > u32::MAX as u64 || dst_row_raw > u32::MAX as u64 {
            if !cont() {
                break;
            }
            owb -= 1;
            continue;
        }
        let src_row_bytes = round_up(src_row_raw, 256) as u32;
        let dst_row_bytes = round_up(dst_row_raw, 256) as u32;
        let nbpr = (ow + owb - 1) / owb;
        let nblocks = total_rows as u64 * nbpr as u64;
        let blk_threads = if nblocks < max_hvx as u64 { nblocks as u32 } else { max_hvx };

        for pass in 0..2 {
            let kt = if pass == 0 { IM2COL_BLOCKED_DMA } else { IM2COL_BLOCKED_COPY };
            let total = im2col_layout_total(
                src_row_bytes,
                dst_row_bytes,
                blk_threads,
                im2col_scratch_bytes(kt, patch_stride),
            );
            if total > vtcm_size {
                continue;
            }
            let mut kp: Im2colKp = zeroed();
            kp.kernel_type = kt;
            kp.n_hvx = blk_threads as u8;
            kp.vtcm_size = total as u32;
            kp.src_row_bytes = src_row_bytes;
            kp.dst_row_bytes = dst_row_bytes;
            kp.owb = owb;
            kp.wb = wb as u32;
            kp.nbpr = nbpr;
            kp.ic = ic;
            kp.id = 1;
            kp.ih = ih;
            kp.iw = iw;
            kp.kd = 1;
            kp.kh = kh;
            kp.kw = kw;
            kp.od = 1;
            kp.oh = oh;
            kp.ow = ow;
            kp.patch_stride = patch_stride;
            kp.total_rows = total_rows;
            kp.div_oh = init_fastdiv(oh);
            kp.div_od = init_fastdiv(1);
            kp.div_nbpr = init_fastdiv(nbpr);
            return Some(pack(&kp));
        }
        if !cont() {
            break;
        }
        owb -= 1;
    }
    None
}

// ---------------------------------------------------------------- cpy

const COPY_1D_CONTIG: u8 = 1;
const COPY_SAMESHAPE_SAMETYPE: u8 = 2;
const COPY_SAMESHAPE_CONVERT: u8 = 3;
const COPY_RESHAPE: u8 = 4;
const COPY_SCALAR: u8 = 5;
const COPY_GATHER_ROWS: u8 = 6;
const COPY_TRANSPOSE: u8 = 7;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct CpyConvert {
    blk_rows: u32,
    div_ne01: Fastdiv,
    div_ne02_ne01: Fastdiv,
}
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct CpyReshape {
    div_ne0: Fastdiv,
    div_ne1_ne0: Fastdiv,
    div_ne2_ne1_ne0: Fastdiv,
    div_ne00: Fastdiv,
    div_ne01_ne00: Fastdiv,
    div_ne02_ne01_ne00: Fastdiv,
}
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct CpyGather {
    na: u32,
    nb: u32,
    ne: u32,
    rg: u32,
    vg: u32,
    nr_max: u32,
    v1: u32,
    span1: u32,
    region_size: u32,
    slice: u32,
    total_rows: u32,
    rows_per_hvx: u32,
    b_dense: u8,
    pad: [u8; 3],
}
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct CpyTranspose {
    ne: [u32; 3],
    src_nb: [u32; 3],
    dst_nb: [u32; 3],
    div_nkb: Fastdiv,
    div_n0b: Fastdiv,
    div_ne2: Fastdiv,
    blk0: u32,
    blkk: u32,
    n0b: u32,
    nkb: u32,
    in_stride: u32,
    out_stride: u32,
    in_buf_size: u32,
    out_buf_size: u32,
    total_tiles: u32,
    elem_size: u8,
    packed: u8,
    log2_m: u8,
    log2_r: u8,
}

#[repr(C)]
struct CpyKp {
    kernel_type: u8,
    src0_type_size: u8,
    dst_type_size: u8,
    n_hvx: u8,
    total_elems: u32,
    total_rows: u32,
    vtcm_size: u32,
    u: [u8; 100],
}
impl Default for CpyKp {
    fn default() -> Self {
        CpyKp {
            kernel_type: 0,
            src0_type_size: 0,
            dst_type_size: 0,
            n_hvx: 0,
            total_elems: 0,
            total_rows: 0,
            vtcm_size: 0,
            u: [0u8; 100],
        }
    }
}
impl CpyKp {
    fn set_u<T: Copy>(&mut self, v: &T) {
        let n = core::mem::size_of::<T>();
        assert!(n <= 100);
        unsafe {
            core::ptr::copy_nonoverlapping(v as *const T as *const u8, self.u.as_mut_ptr(), n);
        }
    }
}

fn gather_rows_outer_contiguous(t: &T) -> bool {
    let mut next_nb = t.nb[1] * t.ne[1];
    for i in 2..4 {
        if t.ne[i] != 1 && t.nb[i] != next_nb {
            return false;
        }
        next_nb *= t.ne[i];
    }
    true
}

fn gather_layout_total_per_hvx(vg: u32, region_size: u32, nr_max: u32, ne: u32, src_es: u32, dst_es: u32) -> u64 {
    let vec_bytes = vg as u64 * 128;
    let region_aligned = round_up(region_size as u64, 128);
    let gather_bytes = round_up(nr_max as u64 * ne as u64 * src_es as u64, 128);
    let out_aligned = if dst_es > src_es { 2 * gather_bytes } else { gather_bytes };
    vec_bytes * 3 + region_aligned * 2 + out_aligned * 2
}

#[allow(clippy::too_many_arguments)]
fn gather_rows_solve_layout(
    na: u32,
    a_nb1: u32,
    nb: u32,
    b_nb1: u32,
    b_dense: bool,
    src_es: u32,
    dst_es: u32,
    total_rows: u32,
    n_hvx: u32,
    mdev_count: u32,
    vtcm_size: u64,
) -> Option<CpyGather> {
    let max_ne0 = 128 / src_es;
    let ne = na + nb;
    if ne == 0 || ne > max_ne0 {
        return None;
    }
    if (src_es != 4 && src_es != 2) || (dst_es != 4 && dst_es != 2) {
        return None;
    }
    let v_lanes = 128 / src_es;
    let g = gcd_u32(ne, v_lanes);
    let rg = v_lanes / g;
    let vg = ne / g;
    let slice = ((vtcm_size / n_hvx as u64) & !127u64) as u32;
    let total_chunks = total_rows / rg;
    let chunks_per_dev = total_chunks.div_ceil(mdev_count);
    let max_rows_per_dev = if mdev_count > 1 && total_chunks >= mdev_count {
        chunks_per_dev * rg + (total_rows % rg)
    } else {
        total_rows
    };
    let rows_per_hvx = round_up(((max_rows_per_dev + n_hvx - 1) / n_hvx) as u64, rg as u64) as u32;

    let max_es = src_es.max(dst_es);
    let fixed = 3 * vg * 128;
    let per_row = a_nb1 + if nb > 0 { if b_dense { b_nb1 } else { nb * b_nb1 } } else { 0 } + ne * max_es;
    if slice <= fixed + 2 * per_row {
        return None;
    }
    let avail_per_buf = (slice - fixed) / 2;
    let mut nr_max = (avail_per_buf / per_row).min(rows_per_hvx);
    if src_es == 2 {
        let per_row_region = a_nb1 + if nb > 0 { if b_dense { b_nb1 } else { nb * b_nb1 } } else { 0 };
        if per_row_region > 0 {
            nr_max = nr_max.min(1 + 32768 / per_row_region);
        }
    }
    if nr_max >= rg {
        nr_max = (nr_max / rg) * rg;
    }

    let mut v1 = 0u32;
    let mut span1 = 0u32;
    let mut region_size = 0u32;
    while nr_max > 0 {
        v1 = round_up(((nr_max - 1) * a_nb1 + na * src_es) as u64, 128) as u32;
        if nb > 0 {
            if b_dense {
                span1 = src_es;
                region_size = v1 + (nr_max - 1) * b_nb1 + nb * src_es;
            } else {
                span1 = (nr_max - 1) * b_nb1 + src_es;
                region_size = v1 + nb * span1;
            }
        } else {
            span1 = 0;
            region_size = v1;
        }
        let total_per_hvx = gather_layout_total_per_hvx(vg, region_size, nr_max, ne, src_es, dst_es);
        if (src_es != 2 || region_size <= 32768) && total_per_hvx <= slice as u64 {
            break;
        }
        nr_max = if nr_max > rg { nr_max - rg } else { nr_max - 1 };
    }
    if nr_max == 0 {
        return None;
    }
    Some(CpyGather {
        na,
        nb,
        ne,
        rg,
        vg,
        nr_max,
        v1,
        span1,
        region_size,
        slice,
        total_rows,
        rows_per_hvx,
        b_dense: b_dense as u8,
        pad: [0; 3],
    })
}

const COPY_TRANSPOSE_BLK_BYTES: u32 = 64 * 1024;
const COPY_TRANSPOSE_MAX_PERIOD: u64 = 8;

fn cpy_transpose_layout_build(tp: &mut CpyTranspose, blk_bytes: u32) -> bool {
    let ne0 = tp.ne[0];
    let nek = tp.ne[1];
    let es = tp.elem_size as u32;
    let epv = 128 / es;
    let blk0;
    let mut blkk;
    if tp.packed != 0 {
        blk0 = ne0;
        blkk = blk_bytes / (ne0 * es);
        if es == 2 && blkk as i64 > 16384 / ne0 as i64 - 64 {
            blkk = (16384 / ne0) - 64;
        }
        if blkk > nek {
            blkk = nek;
        }
        if blkk == 0 {
            return false;
        }
    } else if nek <= epv {
        blkk = nek;
        let mut b0 = blk_bytes / (nek * es);
        b0 -= b0 % epv;
        let cap = round_up(ne0 as u64, epv as u64) as u32;
        if b0 > cap {
            b0 = cap;
        }
        if b0 < epv {
            return false;
        }
        blk0 = b0;
    } else {
        let mut b0 = round_up(ne0 as u64, epv as u64) as u32;
        if b0 > 256 {
            b0 = 256;
        }
        blk0 = b0;
        let mut k = blk_bytes / (blk0 * es);
        k -= k % epv;
        let max_blkk = (if es == 2 { 512 } else { 4096 }) / es;
        if k > max_blkk {
            k = max_blkk;
        }
        let cap = round_up(nek as u64, epv as u64) as u32;
        if k > cap {
            k = cap;
        }
        if k < epv {
            return false;
        }
        blkk = k;
    }

    tp.blk0 = blk0;
    tp.blkk = blkk;
    tp.n0b = (ne0 + blk0 - 1) / blk0;
    tp.nkb = (nek + blkk - 1) / blkk;
    let pad = if es == 2 { 2 } else { 4 };
    tp.in_stride = blkk * es + pad;
    tp.out_stride = blk0 * es;
    tp.in_buf_size = round_up(blk0 as u64 * tp.in_stride as u64 + if tp.packed != 0 { 128 } else { 0 }, 128) as u32;
    tp.out_buf_size = round_up(blkk as u64 * tp.out_stride as u64, 128) as u32;
    tp.log2_m = if es == 2 { 0 } else { es.trailing_zeros() as u8 - 2 };
    tp.log2_r = (if tp.packed != 0 { ne0 } else { epv }).trailing_zeros() as u8;
    true
}

fn solve_cpy_transpose(src0: &T, dst: &T, type_size: u32) -> Option<(CpyTranspose, u32, u64)> {
    let dst_cont = dst.is_contiguous();
    if !dst_cont && !src0.same_shape(dst) {
        return None;
    }
    let mut ne = [0u64; 4];
    let mut nbs = [0u64; 4];
    let mut nbd = [0u64; 4];
    let mut dst_stride = type_size as u64;
    let mut n = 0usize;
    for d in 0..4 {
        let sd = if dst_cont { dst_stride } else { dst.nb[d] as u64 };
        dst_stride *= src0.ne[d] as u64;
        if src0.ne[d] == 1 {
            continue;
        }
        if n > 0 && src0.nb[d] as u64 == nbs[n - 1] * ne[n - 1] && sd == nbd[n - 1] * ne[n - 1] {
            ne[n - 1] *= src0.ne[d] as u64;
            continue;
        }
        ne[n] = src0.ne[d] as u64;
        nbs[n] = src0.nb[d] as u64;
        nbd[n] = sd;
        n += 1;
    }
    let mut es = type_size as u64;
    for i in 0..n {
        if nbs[i] == type_size as u64 && nbd[i] == type_size as u64 {
            es *= ne[i];
            for j in i..n - 1 {
                ne[j] = ne[j + 1];
                nbs[j] = nbs[j + 1];
                nbd[j] = nbd[j + 1];
            }
            n -= 1;
            break;
        }
    }
    if es > 128 || (es & (es - 1)) != 0 {
        return None;
    }

    let mut a: i64 = -1;
    let mut k: i64 = -1;
    for i in 0..n {
        if a < 0 && nbd[i] == es {
            a = i as i64;
        }
        if k < 0 && nbs[i] == es {
            k = i as i64;
        }
    }
    if a < 0 || k < 0 || a == k {
        return None;
    }
    let (a, k) = (a as usize, k as usize);

    let mut tp = CpyTranspose::default();
    tp.elem_size = es as u8;
    tp.ne = [ne[a] as u32, ne[k] as u32, 1];
    tp.src_nb[0] = nbs[a] as u32;
    tp.dst_nb[0] = nbd[k] as u32;
    tp.packed = 0;
    if nbd[k] == ne[a] * es && ne[a] * es < 128 {
        let g = ne[a] & (0u64.wrapping_sub(ne[a]));
        let p = ne[a] / g;
        if p <= COPY_TRANSPOSE_MAX_PERIOD {
            tp.packed = p as u8;
        }
    }
    let mut ne3 = 1u64;
    let mut m = 0usize;
    for i in 0..n {
        if i == a || i == k {
            continue;
        }
        if m == 0 {
            tp.ne[2] = ne[i] as u32;
        } else {
            ne3 = ne[i];
        }
        tp.src_nb[1 + m] = nbs[i] as u32;
        tp.dst_nb[1 + m] = nbd[i] as u32;
        m += 1;
    }

    let n_hvx = N_HVX;
    let vtcm_size = vtcm_usable();
    let mut blk_bytes = COPY_TRANSPOSE_BLK_BYTES;
    let mut vtcm;
    loop {
        if !cpy_transpose_layout_build(&mut tp, blk_bytes) {
            return None;
        }
        vtcm = n_hvx as u64 * 2 * (tp.in_buf_size as u64 + tp.out_buf_size as u64);
        if vtcm <= vtcm_size {
            break;
        }
        blk_bytes /= 2;
    }
    let total_tiles = tp.n0b as u64 * tp.nkb as u64 * tp.ne[2] as u64 * ne3;
    if total_tiles > u32::MAX as u64 {
        return None;
    }
    tp.total_tiles = total_tiles as u32;
    tp.div_nkb = init_fastdiv(tp.nkb);
    tp.div_n0b = init_fastdiv(tp.n0b);
    tp.div_ne2 = init_fastdiv(tp.ne[2]);
    Some((tp, n_hvx, vtcm))
}

fn copy_convert_solve_layout(ne00: u32, ne01: u32, src_ts: u32, dst_ts: u32, n_hvx: u32) -> (u32, u64) {
    let src_stride = round_up(ne00 as u64 * src_ts as u64, 256) as u32;
    let dst_stride = round_up(ne00 as u64 * dst_ts as u64, 256) as u32;
    let max_row = src_stride.max(dst_stride);
    let mut blk_rows = (32 * 1024) / max_row;
    if blk_rows > ne01 {
        blk_rows = ne01;
    }
    if blk_rows == 0 {
        blk_rows = 1;
    }
    let src0_buf = blk_rows * src_stride;
    let dst_buf = blk_rows * dst_stride;
    let total = (2 * src0_buf as u64 + 2 * dst_buf as u64) * n_hvx as u64;
    (blk_rows, total)
}

fn solve_cpy(op: &Op) -> Option<[i32; HTP_OP_MAX_KERN_PARAMS]> {
    let src0 = op.src.first().copied()?;
    let dst = op.dst;
    let okty = |t: u32| matches!(t, HTP_TYPE_F32 | HTP_TYPE_F16 | HTP_TYPE_I32);
    if !okty(src0.ty) || !okty(dst.ty) {
        return None;
    }
    let nelem_src = src0.nelements();
    let nelem_dst = dst.nelements();
    if nelem_src != nelem_dst || nelem_src < 0 {
        return None;
    }
    let src_ts = type_size(src0.ty) as u32;
    let dst_ts = type_size(dst.ty) as u32;
    let mut kp = CpyKp {
        src0_type_size: src_ts as u8,
        dst_type_size: dst_ts as u8,
        total_elems: nelem_src as u32,
        ..Default::default()
    };

    if nelem_src == 0 {
        kp.kernel_type = COPY_1D_CONTIG;
        return Some(pack(&kp));
    }
    if nelem_src == 1 {
        if src0.ty == dst.ty {
            kp.kernel_type = COPY_SCALAR;
            return Some(pack(&kp));
        }
        let ok = (src0.ty == HTP_TYPE_F32 && dst.ty == HTP_TYPE_I32)
            || (src0.ty == HTP_TYPE_I32 && dst.ty == HTP_TYPE_F32)
            || (src0.ty == HTP_TYPE_F32 && dst.ty == HTP_TYPE_F16)
            || (src0.ty == HTP_TYPE_F16 && dst.ty == HTP_TYPE_F32);
        if !ok {
            return None;
        }
        kp.kernel_type = COPY_SCALAR;
        return Some(pack(&kp));
    }

    let sametype = src0.ty == dst.ty;
    let same_extents = src0.same_shape(dst);
    let transposed = src0.is_transposed()
        || dst.is_transposed()
        || src0.nb[0] != src_ts as i64
        || dst.nb[0] != dst_ts as i64
        || src0.nb[1] < src0.row_size()
        || dst.nb[1] < dst.row_size();
    let sameshape = same_extents && !transposed;
    let src_contig = src0.is_contiguous();
    let dst_contig = dst.is_contiguous();
    let n_hvx = N_HVX;
    let mdev_count = MDEV;
    let vtcm_size = vtcm_usable();

    if sametype && src_contig && dst_contig {
        kp.kernel_type = COPY_1D_CONTIG;
        return Some(pack(&kp));
    }

    let max_gather_ne0 = 128 / src_ts;
    let total_rows = src0.nrows() as u32;
    if (src0.ty == HTP_TYPE_F32 || src0.ty == HTP_TYPE_F16)
        && (dst.ty == HTP_TYPE_F32 || dst.ty == HTP_TYPE_F16)
        && dst_contig
        && !src_contig
        && src0.nb[0] == src_ts as i64
        && src0.ne[0] as u32 <= max_gather_ne0
        && src0.nb[1] >= src0.ne[0] * src_ts as i64
        && total_rows > 1
        && gather_rows_outer_contiguous(src0)
    {
        if let Some(g) = gather_rows_solve_layout(
            src0.ne[0] as u32,
            src0.nb[1] as u32,
            0,
            0,
            false,
            src_ts,
            dst_ts,
            total_rows,
            n_hvx,
            mdev_count,
            vtcm_size,
        ) {
            kp.kernel_type = COPY_GATHER_ROWS;
            kp.n_hvx = n_hvx as u8;
            kp.vtcm_size = g.slice * n_hvx;
            kp.set_u(&g);
            return Some(pack(&kp));
        }
    }

    if sametype {
        if let Some((tp, nh, vtcm)) = solve_cpy_transpose(src0, dst, src_ts) {
            let _ = nh;
            kp.kernel_type = COPY_TRANSPOSE;
            kp.n_hvx = n_hvx as u8;
            kp.vtcm_size = vtcm as u32;
            kp.set_u(&tp);
            return Some(pack(&kp));
        }
        if sameshape {
            kp.kernel_type = COPY_SAMESHAPE_SAMETYPE;
            kp.total_rows = src0.nrows() as u32;
            return Some(pack(&kp));
        }
        kp.kernel_type = COPY_RESHAPE;
        kp.n_hvx = n_hvx as u8;
        let r = CpyReshape {
            div_ne0: init_fastdiv(dst.ne[0] as u32),
            div_ne1_ne0: init_fastdiv((dst.ne[1] * dst.ne[0]) as u32),
            div_ne2_ne1_ne0: init_fastdiv((dst.ne[2] * dst.ne[1] * dst.ne[0]) as u32),
            div_ne00: init_fastdiv(src0.ne[0] as u32),
            div_ne01_ne00: init_fastdiv((src0.ne[1] * src0.ne[0]) as u32),
            div_ne02_ne01_ne00: init_fastdiv((src0.ne[2] * src0.ne[1] * src0.ne[0]) as u32),
        };
        kp.set_u(&r);
        return Some(pack(&kp));
    }
    if !sameshape {
        return None;
    }
    let valid_conversion = (src0.ty == HTP_TYPE_F32 && dst.ty == HTP_TYPE_F16)
        || (src0.ty == HTP_TYPE_F16 && dst.ty == HTP_TYPE_F32)
        || (src0.ty == HTP_TYPE_F32 && dst.ty == HTP_TYPE_I32)
        || (src0.ty == HTP_TYPE_I32 && dst.ty == HTP_TYPE_F32);
    if !valid_conversion {
        return None;
    }
    let (blk_rows, total) = copy_convert_solve_layout(src0.ne[0] as u32, src0.ne[1] as u32, src_ts, dst_ts, n_hvx);
    if total > vtcm_size {
        return None;
    }
    kp.kernel_type = COPY_SAMESHAPE_CONVERT;
    kp.total_rows = src0.nrows() as u32;
    kp.n_hvx = n_hvx as u8;
    kp.vtcm_size = total as u32;
    let c = CpyConvert {
        blk_rows,
        div_ne01: init_fastdiv(src0.ne[1] as u32),
        div_ne02_ne01: init_fastdiv((src0.ne[2] * src0.ne[1]) as u32),
    };
    kp.set_u(&c);
    Some(pack(&kp))
}


// ---------------------------------------------------------------- binary

#[repr(C)]
#[derive(Default)]
struct BinaryKp {
    kernel_type: u8,
    flags: u8,
    n_srcs: u8,
    src0_elem_size: u8,
    src1_elem_size: u8,
    dst_elem_size: u8,
    n_hvx: u32,
    rows_per_buffer: u32,
    src0_row_size_aligned: u32,
    src1_row_size_aligned: u32,
    dst_row_size_aligned: u32,
    src1_size: u32,
    src2_size: u32,
    vtcm_size: u32,
    chunk_size: u32,
    div_ne01: Fastdiv,
    div_ne012: Fastdiv,
    div_ne11: Fastdiv,
    div_ne12: Fastdiv,
    div_ne13: Fastdiv,
}

const BIN_SAME_SHAPE: u8 = 0;
const BIN_ROW_BCAST: u8 = 1;
const BIN_SCALAR: u8 = 2;
const BIN_COMPLEX: u8 = 6;
const BIN_REPEAT: u8 = 7;
const BIN_CHUNKED: u8 = 8;

const BIN_FLAG_SPLIT_NE01: u8 = 1 << 0;
const BIN_FLAG_SPLIT_NE02: u8 = 1 << 1;
const BIN_FLAG_SRC1_STRIDED: u8 = 1 << 2;
const BIN_FLAG_SCALAR: u8 = 1 << 3;

fn strides_safe(src0: &T, dst: &T, se0: i64, sd: i64) -> bool {
    if (src0.ne[0] != 1 && src0.nb[0] != se0) || (dst.ne[0] != 1 && dst.nb[0] != sd) {
        return false;
    }
    if (src0.ne[1] > 1 && src0.nb[1] < src0.ne[0] * se0) || (dst.ne[1] > 1 && dst.nb[1] < dst.ne[0] * sd) {
        return false;
    }
    true
}

/// htp_binary_vtcm_layout_build 的 (rows_per_buffer, total_bytes)
fn binary_layout(kp: &BinaryKp, vtcm_size: u64) -> (u32, u64) {
    let n_hvx = kp.n_hvx;
    if n_hvx == 0 {
        return (0, 0);
    }
    let n_srcs = if kp.n_srcs > 2 { kp.n_srcs } else { 2 } as u64;
    if kp.kernel_type == BIN_CHUNKED {
        let src0_chunk = round_up(kp.chunk_size as u64 * kp.src0_elem_size as u64, 128);
        let src1_chunk = round_up(kp.chunk_size as u64 * kp.src1_elem_size as u64, 128);
        let dst_chunk = round_up(kp.chunk_size as u64 * kp.dst_elem_size as u64, 128);
        if src0_chunk == 0 || src1_chunk == 0 || dst_chunk == 0 {
            return (0, 0);
        }
        let is_scalar = (kp.flags & BIN_FLAG_SCALAR) != 0;
        let src0_per = 2 * src0_chunk;
        let src1_per = if is_scalar { 0 } else { 2 * (n_srcs - 1) * src1_chunk };
        let dst_per = 2 * dst_chunk;
        let src0_total = n_hvx as u64 * src0_per;
        let src1_total = if is_scalar { 128 } else { n_hvx as u64 * src1_per };
        let dst_total = n_hvx as u64 * dst_per;
        let off = src0_total + src1_total + dst_total;
        if off > vtcm_size {
            return (0, 0);
        }
        return (1, off);
    }

    let spad_row_total = if kp.kernel_type == BIN_SAME_SHAPE {
        2 * (kp.src0_row_size_aligned as u64
            + (n_srcs - 1) * kp.src1_row_size_aligned as u64
            + kp.dst_row_size_aligned as u64)
    } else {
        2 * (kp.src0_row_size_aligned as u64 + kp.dst_row_size_aligned as u64)
    };
    let static_vtcm = kp.src1_size as u64 + kp.src2_size as u64;
    if spad_row_total == 0 || vtcm_size < static_vtcm {
        return (0, 0);
    }
    let rows_per_buffer = if kp.rows_per_buffer > 0 {
        kp.rows_per_buffer as u64
    } else {
        (vtcm_size - static_vtcm) / (n_hvx as u64 * spad_row_total)
    };
    if rows_per_buffer == 0 {
        return (0, 0);
    }
    let src0_per = rows_per_buffer * 2 * kp.src0_row_size_aligned as u64;
    let dst_per = rows_per_buffer * 2 * kp.dst_row_size_aligned as u64;
    let src1_per = if kp.kernel_type == BIN_SAME_SHAPE {
        rows_per_buffer * 2 * (n_srcs - 1) * kp.src1_row_size_aligned as u64
    } else {
        0
    };
    let src0_total = n_hvx as u64 * src0_per;
    let src1_total = if kp.src1_size > 0 { kp.src1_size as u64 } else { n_hvx as u64 * src1_per };
    let src2_total = kp.src2_size as u64;
    let dst_total = n_hvx as u64 * dst_per;
    (rows_per_buffer as u32, src0_total + src1_total + src2_total + dst_total)
}

/// htp_binary_solve_chunked：把 kp 改成 CHUNKED 并落 vtcm_size
fn binary_solve_chunked(
    kp: &mut BinaryKp,
    total_elems: u32,
    src0_es: u32,
    src1_es: u32,
    dst_es: u32,
    max_hvx: u32,
    n_srcs: u32,
    is_scalar: bool,
    vtcm_size: u64,
) -> bool {
    let n_bufs = if is_scalar { 2 } else { n_srcs as u64 + 1 };
    let elem_size = src0_es.max(src1_es).max(dst_es);
    let scalar_bytes = if is_scalar { 128u64 } else { 0 };
    let budget_per_buf = if max_hvx > 0 && vtcm_size > scalar_bytes {
        align_down((vtcm_size - scalar_bytes) / (2 * max_hvx as u64 * n_bufs), 128)
    } else {
        0
    };
    let max_chunk_bytes = if budget_per_buf > 0 && budget_per_buf < 32768 {
        budget_per_buf as u32
    } else {
        32768
    };
    let max_chunk_elems = max_chunk_bytes / elem_size;
    if max_chunk_elems == 0 {
        return false;
    }
    let min_chunk_elems = 256.min(max_chunk_elems);
    let target = round_up(
        ((total_elems as u64 + 2 * max_hvx as u64 - 1) / (2 * max_hvx as u64)) as u64,
        32,
    ) as u32;
    let chunk_size = if target < min_chunk_elems {
        min_chunk_elems
    } else if target > max_chunk_elems {
        max_chunk_elems
    } else {
        target
    };
    let total_chunks = (total_elems + chunk_size - 1) / chunk_size;
    let n_hvx = if total_chunks >= 2 { max_hvx.min(total_chunks) } else { 1 };

    kp.kernel_type = BIN_CHUNKED;
    kp.n_hvx = n_hvx;
    kp.n_srcs = n_srcs as u8;
    kp.rows_per_buffer = 1;
    kp.src0_elem_size = src0_es as u8;
    kp.src1_elem_size = src1_es as u8;
    kp.dst_elem_size = dst_es as u8;
    kp.src1_size = 0;
    kp.chunk_size = chunk_size;
    if is_scalar {
        kp.flags |= BIN_FLAG_SCALAR;
    } else {
        kp.flags &= !BIN_FLAG_SCALAR;
    }
    let (rpb, total) = binary_layout(kp, vtcm_size);
    if total == 0 || total > vtcm_size {
        let _ = rpb;
        return false;
    }
    kp.vtcm_size = total as u32;
    true
}

fn solve_binary_impl(op: &Op) -> Option<[i32; HTP_OP_MAX_KERN_PARAMS]> {
    let src0 = op.src.first().copied()?;
    let src1 = op.src.get(1).copied()?;
    let dst = op.dst;
    let f32f16 = |t: u32| t == HTP_TYPE_F32 || t == HTP_TYPE_F16;
    if !f32f16(src0.ty) || !f32f16(src1.ty) || !f32f16(dst.ty) || !src0.same_shape(dst) {
        return None;
    }
    let permuted = |t: &T| t.nb[0] > t.nb[1] || t.nb[1] > t.nb[2] || t.nb[2] > t.nb[3];
    if permuted(src0) || permuted(dst) || !src1.can_repeat_to(src0) {
        return None;
    }
    if !src1.is_contiguous_rows() && !permuted(src1) {
        return None;
    }

    let max_hvx_sess = N_HVX;
    let vtcm_size = vtcm_usable();
    let src0_es = type_size(src0.ty);
    let src1_es = type_size(src1.ty);
    let dst_es = type_size(dst.ty);
    let table_es = if src0.ty == HTP_TYPE_F16 && src1.ty == HTP_TYPE_F16 && dst.ty == HTP_TYPE_F16 {
        2
    } else {
        4
    };
    let src0_row = src0.ne[0] * src0_es;
    let src1_row = src1.ne[0] * src1_es;
    let dst_row = dst.ne[0] * dst_es;
    let src0_rsa = round_up(src0_row as u64, 128);
    let src1_rsa = round_up(src1_row as u64, 128);
    let dst_rsa = round_up(dst_row as u64, 128);
    if !strides_safe(src0, dst, src0_es, dst_es) {
        return None;
    }

    let mut kp: BinaryKp = zeroed();
    kp.src0_elem_size = src0_es as u8;
    kp.src1_elem_size = src1_es as u8;
    kp.dst_elem_size = dst_es as u8;

    let kernel_type: u8;
    let mut src1_size: u64 = 0;
    let src2_size: u64 = 0;

    let is_contig = src0.is_contiguous() && src1.is_contiguous() && dst.is_contiguous();
    let is_scalar_broadcast = src1.nelements() == 1;
    if is_contig && (src0.same_shape(src1) || is_scalar_broadcast) {
        kp.src0_row_size_aligned = src0_rsa as u32;
        kp.src1_row_size_aligned = src1_rsa as u32;
        kp.dst_row_size_aligned = dst_rsa as u32;
        if !binary_solve_chunked(
            &mut kp,
            src0.nelements() as u32,
            src0_es as u32,
            src1_es as u32,
            dst_es as u32,
            max_hvx_sess,
            2,
            is_scalar_broadcast,
            vtcm_size,
        ) {
            return None;
        }
        return Some(pack(&kp));
    }

    let is_scalar = src1.ne[0] == 1;
    let is_row_bcast =
        !is_scalar && src1.ne[0] == src0.ne[0] && src0.nrows() > 1 && src1.is_vector();
    let is_same_shape = !is_scalar
        && src1.nb[0] == src1_es
        && src1.ne[0] == src0.ne[0]
        && src1.ne[1] == src0.ne[1]
        && (src1.ne[2] == src0.ne[2] || src1.ne[2] == 1)
        && (src1.ne[3] == src0.ne[3] || src1.ne[3] == 1);

    if is_row_bcast {
        kernel_type = BIN_ROW_BCAST;
        src1_size = round_up(src1.ne[0] as u64 * table_es as u64, 128);
        if src1.nb[0] != src1_es {
            kp.flags |= BIN_FLAG_SRC1_STRIDED;
        }
    } else if is_scalar {
        src1_size = round_up(src1.nelements() as u64 * table_es as u64, 128);
        if src1_size > vtcm_size {
            return None;
        }
        kernel_type = BIN_SCALAR;
        if !src1.is_contiguous() {
            kp.flags |= BIN_FLAG_SRC1_STRIDED;
        }
    } else if is_same_shape {
        kernel_type = BIN_SAME_SHAPE;
    } else {
        src1_size = round_up(src1.nelements() as u64 * src1_es as u64 + 128, 128);
        if src1_size > vtcm_size {
            return None;
        }
        kernel_type = if src1.ne[0] == src0.ne[0] { BIN_COMPLEX } else { BIN_REPEAT };
        if !src1.is_contiguous() {
            kp.flags |= BIN_FLAG_SRC1_STRIDED;
        }
    }

    let src0_nrows = src0.nrows() as u32;
    let min_rows_per_hvx = ((128 + dst_row - 1) / dst_row).max(1) as u32;
    let max_hvx = (src0_nrows / min_rows_per_hvx).max(1);

    kp.kernel_type = kernel_type;
    kp.n_hvx = max_hvx_sess.min(max_hvx);
    kp.n_srcs = 2;
    kp.src0_row_size_aligned = src0_rsa as u32;
    kp.src1_row_size_aligned = src1_rsa as u32;
    kp.dst_row_size_aligned = dst_rsa as u32;
    kp.src1_size = src1_size as u32;
    kp.src2_size = src2_size as u32;

    let src0_contig_dim1 = src0.nb[2] == src0.ne[1] * src0.nb[1];
    let src1_contig_dim1 = src1.nb[2] == src1.ne[1] * src1.nb[1];
    let dst_contig_dim1 = dst.nb[2] == src0.ne[1] * dst.nb[1];
    let src0_contig_dim2 = src0.nb[3] == src0.ne[2] * src0.nb[2];
    let src1_contig_dim2 = src1.nb[3] == src1.ne[2] * src1.nb[2];
    let dst_contig_dim2 = dst.nb[3] == src0.ne[2] * dst.nb[2];

    let mut split_at_ne01 = false;
    if src0.ne[2] > 1 {
        if kernel_type == BIN_SAME_SHAPE {
            split_at_ne01 =
                src1.ne[2] != src0.ne[2] || !src0_contig_dim1 || !src1_contig_dim1 || !dst_contig_dim1;
        } else if kernel_type == BIN_ROW_BCAST {
            split_at_ne01 = !src0_contig_dim1 || !dst_contig_dim1;
        } else {
            split_at_ne01 = true;
        }
    }
    if split_at_ne01 {
        kp.flags |= BIN_FLAG_SPLIT_NE01;
    }
    let mut split_at_ne02 = false;
    if src0.ne[3] > 1 {
        if kernel_type == BIN_SAME_SHAPE {
            split_at_ne02 =
                src1.ne[3] != src0.ne[3] || !src0_contig_dim2 || !src1_contig_dim2 || !dst_contig_dim2;
        } else if kernel_type == BIN_ROW_BCAST {
            split_at_ne02 = !src0_contig_dim2 || !dst_contig_dim2;
        } else {
            split_at_ne02 = true;
        }
    }
    if split_at_ne02 {
        kp.flags |= BIN_FLAG_SPLIT_NE02;
    }

    kp.div_ne01 = init_fastdiv(src0.ne[1] as u32);
    kp.div_ne012 = init_fastdiv((src0.ne[1] * src0.ne[2]) as u32);
    kp.div_ne11 = init_fastdiv(src1.ne[1] as u32);
    kp.div_ne12 = init_fastdiv(src1.ne[2] as u32);
    kp.div_ne13 = init_fastdiv(src1.ne[3] as u32);

    let (rpb, total) = binary_layout(&kp, vtcm_size);
    if rpb == 0 || total > vtcm_size {
        return None;
    }
    kp.rows_per_buffer = rpb;
    kp.vtcm_size = total as u32;
    Some(pack(&kp))
}


// ---------------------------------------------------------------- flash attn

const FA_KERNEL_HVX: u8 = 1;
const FA_KERNEL_HMX_F16: u8 = 2;
const FA_KERNEL_HMX_W8A8: u8 = 3;
const FA_FLAG_HEAD_SPLIT: u8 = 1 << 1;
const FA_FLAG_MASK_BCAST: u8 = 1 << 2;
const FA_FLAG_PIPELINE: u8 = 1 << 3;
const FA_FLAG_INDEXED_BIAS: u8 = 1 << 4;
const FA_FLAG_BIAS_F32: u8 = 1 << 5;
const FA_MAX_KV_BLOCKS: u32 = 1024;
const FA_MIN_KV_BLOCKS: u32 = 3;
const HTP_FA_HMX_TILE_SIZE: u64 = 2048;
const HMX_FP16_TILE_N_ROWS: u64 = 32;
const HMX_FP16_TILE_N_COLS: u64 = 32;
const HMX_W8A8_ACT_TILE_N_ROWS: u64 = 64;
const HMX_W8A8_TILE_N_COLS: u64 = 32;
const HMX_W8A8_ACT_TILE_SIZE: u64 = 2048;
const HMX_W8A8_WT_TILE_SIZE: u64 = 1024;
const HMX_W8A8_BIAS_BANK_SIZE: u64 = 256;
const HMX_FA_DMA_CACHE_SIZE: u64 = 4;
const HVX_FA_DMA_CACHE_SIZE: u64 = 128;
const FA_HVX_BLOCK_SIZE: u64 = 64;
const FA_HVX_G_MAX: u64 = 8;

const OPT_FA_SELECT: i32 = 3;
const OPT_FA_SPLIT: i32 = 1;

#[derive(Clone, Copy, Default)]
struct HmxFaLp {
    kernel_type: u8,
    q_type: u32,
    gqa_factor: u64,
    dk: u64,
    dv: u64,
    br: u64,
    bc: u64,
    n_hvx: u64,
    n_heads: u64,
    pipeline: bool,
    has_mask: bool,
    mask_broadcast: bool,
    has_sinks: bool,
    has_bias: bool,
    n_bins: u64,
    bias_es: u64,
}

fn align_up(v: u64, a: u64) -> u64 {
    round_up(v, a)
}

/// hmx_fa_vtcm_layout_build 的 total_bytes
fn hmx_fa_vtcm_usage(p: &HmxFaLp) -> u64 {
    let is_w8a8 = p.kernel_type == FA_KERNEL_HMX_W8A8;
    let gqa_factor = p.gqa_factor;
    let dk = p.dk;
    let dv = p.dv;
    let br = p.br;
    let bc = p.bc;
    let n_hvx = p.n_hvx;
    let n_heads = p.n_heads;
    let pipeline = p.pipeline;
    let has_mask = p.has_mask;
    let mask_broadcast = p.mask_broadcast;
    let has_sinks = p.has_sinks;

    let g_br = align_up(gqa_factor * br, if is_w8a8 { HMX_W8A8_ACT_TILE_N_ROWS } else { HMX_FP16_TILE_N_ROWS });
    let n_row_tiles_64 = g_br / HMX_W8A8_ACT_TILE_N_ROWS;
    let n_col_tiles = bc / HMX_W8A8_TILE_N_COLS;
    let n_k_tiles = dk / HMX_W8A8_TILE_N_COLS;
    let n_v_tiles = dv / HMX_W8A8_TILE_N_COLS;

    let q_tile_size = if is_w8a8 {
        n_row_tiles_64 * n_k_tiles * HMX_W8A8_ACT_TILE_SIZE
    } else {
        align_up(g_br * dk * 2, HTP_FA_HMX_TILE_SIZE)
    };
    let o_tile_size = if is_w8a8 { 0 } else { align_up(g_br * dv * 2, HTP_FA_HMX_TILE_SIZE) };
    let k_tile_size = if is_w8a8 {
        align_up(n_col_tiles * n_k_tiles * HMX_W8A8_WT_TILE_SIZE, HTP_FA_HMX_TILE_SIZE)
    } else {
        align_up(bc * dk * 2, HTP_FA_HMX_TILE_SIZE)
    };
    let v_tile_size = if is_w8a8 {
        align_up(n_v_tiles * n_col_tiles * HMX_W8A8_WT_TILE_SIZE, HTP_FA_HMX_TILE_SIZE)
    } else {
        align_up(bc * dv * 2, HTP_FA_HMX_TILE_SIZE)
    };
    let s_tile_size = if is_w8a8 {
        n_row_tiles_64 * n_col_tiles * 2 * HMX_W8A8_ACT_TILE_SIZE
    } else {
        align_up(g_br * bc * 2, HTP_FA_HMX_TILE_SIZE)
    };
    let p_tile_size = if is_w8a8 {
        n_row_tiles_64 * n_col_tiles * HMX_W8A8_ACT_TILE_SIZE
    } else {
        align_up(g_br * bc * 2, HTP_FA_HMX_TILE_SIZE)
    };
    let d_tile_size = if is_w8a8 { 0 } else { (g_br / HMX_FP16_TILE_N_ROWS) * HTP_FA_HMX_TILE_SIZE };
    let o_f32_size = align_up(g_br * dv * 4, 128);
    let do_tile_size = n_row_tiles_64 * n_v_tiles * 2 * HMX_W8A8_ACT_TILE_SIZE;

    let k_raw_row_padded = if is_w8a8 {
        round_up((dk / 32) * 34, 128)
    } else {
        round_up(dk * 2, 128)
    };
    let v_raw_row_padded = if is_w8a8 {
        round_up((dv / 32) * 34, 128)
    } else {
        round_up(dv * 2, 128)
    };

    let q_dma_size = align_up(g_br * htp_row_bytes(p.q_type, dk as u32), 128);
    let k_dma_size = align_up(bc * k_raw_row_padded, 128);
    let v_dma_size = align_up(bc * v_raw_row_padded, 128);
    let col_vec_size = align_up(g_br * 4, 256);
    let row_vec_size = align_up(bc * 2, 256);
    let m_line_size = align_up(bc * 2, 128);
    let m_buf_slot = align_up(br * m_line_size, 256);
    let m_buf_slots = if mask_broadcast { HMX_FA_DMA_CACHE_SIZE } else { gqa_factor };
    let m_buf_size = m_buf_slot * m_buf_slots;
    let slopes_size = align_up(g_br * 2, 128);
    let sinks_size = round_up(n_heads * 4, 128);
    let q_scales_size = align_up(g_br * 4, 128);

    let has_bias = p.has_bias;
    let bias_row_bytes = p.n_bins * p.bias_es;
    let bias_tok_bytes = align_up(gqa_factor * bias_row_bytes, 128);
    let bias_tab_size = align_up(br * bias_tok_bytes, 128);
    let bias_idx_row_bytes = align_up(bc * 4, 128);
    let bias_idx_size = align_up(br * bias_idx_row_bytes, 128);
    let bias_row_vecs = (bc / 64) * (p.bias_es / 2);
    let bias_rows_size = n_hvx * (if is_w8a8 { 4 } else { 2 }) * bias_row_vecs * 128;

    let k_scales_size = align_up(bc * 4, 128);
    let k_bias_size = align_up(n_col_tiles * 2 * HMX_W8A8_BIAS_BANK_SIZE, HMX_W8A8_BIAS_BANK_SIZE);
    let v_scales_size = align_up(dv * 4, 128);
    let v_bias_size = align_up(n_v_tiles * 2 * HMX_W8A8_BIAS_BANK_SIZE, HMX_W8A8_BIAS_BANK_SIZE);
    let p_scales_size = align_up(g_br * 4, 128);
    let exp_mdiff_size = align_up(g_br * 4, 128);

    // Group A part 1
    let mut off = q_tile_size;
    if !is_w8a8 {
        off += o_tile_size * 2;
        off += d_tile_size;
        if pipeline {
            off += d_tile_size;
        }
    }
    let off_group_b_c = align_up(off, HTP_FA_HMX_TILE_SIZE);

    // Group B
    let mut b = 0u64;
    b += k_tile_size;
    if pipeline {
        b += k_tile_size;
    }
    b += v_tile_size;
    if pipeline {
        b += v_tile_size;
    }
    b += s_tile_size;
    if pipeline {
        b += s_tile_size;
    }
    b += p_tile_size;
    if pipeline {
        b += p_tile_size;
    }
    if is_w8a8 {
        b += do_tile_size;
    }
    b += col_vec_size * 2; // off_s_rowmax + off_p_rowsum
    b += row_vec_size * 4 * n_hvx;
    if is_w8a8 {
        b += k_scales_size;
        if pipeline {
            b += k_scales_size;
        }
        b += v_scales_size;
        if pipeline {
            b += v_scales_size;
        }
        b += p_scales_size;
        if pipeline {
            b += p_scales_size;
        }
        b += exp_mdiff_size;
        if pipeline {
            b += exp_mdiff_size;
        }
    }
    if is_w8a8 {
        b = align_up(b, HMX_W8A8_BIAS_BANK_SIZE);
        b += k_bias_size;
        if pipeline {
            b += k_bias_size;
        }
        b += v_bias_size;
        if pipeline {
            b += v_bias_size;
        }
    }
    let group_b_size = b;
    let group_c_size = q_dma_size;
    off = off_group_b_c + group_b_size.max(group_c_size);

    // Group A part 2
    if is_w8a8 {
        off += o_f32_size;
    }
    off += k_dma_size * 2;
    off += v_dma_size * 2;
    off += col_vec_size * 2; // m_vec + l_vec
    off += 256 * 2; // hmx scales id/qk
    if has_mask {
        off += m_buf_size;
    }
    off += slopes_size;
    if is_w8a8 {
        off += q_scales_size;
    }
    if has_sinks {
        off += sinks_size;
    }
    if has_bias {
        off += bias_tab_size;
        off += bias_idx_size;
        if pipeline {
            off += bias_idx_size;
        }
        off += bias_rows_size;
    }
    off
}

fn fa_use_multi_thread(kv_blocks: u32, n_hvx: u32, qo_len: u32) -> bool {
    n_hvx >= 2 && (kv_blocks >= FA_MIN_KV_BLOCKS || qo_len >= 32)
}

fn hmx_find_chunk_size(p: &mut HmxFaLp, qo_len: u64, kv_len: u64, vtcm_budget: u64, q_split: u64) -> bool {
    let gqa_factor = p.gqa_factor;
    let n_hvx = p.n_hvx;
    let is_w8a8 = p.kernel_type == FA_KERNEL_HMX_W8A8;
    let t = HMX_FP16_TILE_N_ROWS;
    let br_unit = t.div_ceil(gqa_factor);
    let bc_unit = HMX_FP16_TILE_N_COLS * 2;
    let can_pipeline = kv_len >= FA_MIN_KV_BLOCKS as u64 * bc_unit
        && n_hvx >= 2
        && (!p.has_mask || p.mask_broadcast);
    let br_max = if qo_len >= br_unit { align_down(qo_len, br_unit) } else { br_unit };
    let mut bc_limit = if can_pipeline {
        align_down(kv_len / FA_MIN_KV_BLOCKS as u64, bc_unit)
    } else if kv_len >= bc_unit {
        align_down(kv_len, bc_unit)
    } else {
        bc_unit
    };
    if qo_len <= 16 && kv_len <= 2048 && bc_limit > 256 {
        bc_limit = 256;
    }
    if is_w8a8 && bc_limit > 2048 {
        bc_limit = 2048;
    }
    let c_q_fixed = 800u64;
    let c_iter_base = 200u64;
    let c_softmax = 600u64;
    let c_bias = if p.has_bias { 300u64 } else { 0 };

    let mut best_cost = u64::MAX;
    let mut best_mn = 0u64;
    let mut best_br = 0u64;
    let mut best_bc = 0u64;

    let mut cand = *p;
    cand.pipeline = can_pipeline;

    let mut br = br_max;
    while br >= br_unit {
        cand.br = br;
        let mut bc = bc_limit;
        while bc >= bc_unit {
            cand.bc = bc;
            let vtcm_needed = hmx_fa_vtcm_usage(&cand);
            if vtcm_needed <= vtcm_budget {
                let q_blocks = (qo_len + br - 1) / br;
                let kv_blocks = (kv_len + bc - 1) / bc;
                let actual_hvx = if fa_use_multi_thread(kv_blocks as u32, n_hvx as u32, qo_len as u32) {
                    n_hvx
                } else {
                    1
                };
                let n_rows_g = br * gqa_factor;
                let n_row_vec_cnt = (n_rows_g + 63) / 64;
                let n_use = n_row_vec_cnt.min(actual_hvx);
                let vecs_per_t = if n_use > 0 { (n_row_vec_cnt + n_use - 1) / n_use } else { 1 };
                let c_iter_actual = c_iter_base + (c_softmax + c_bias) * vecs_per_t;
                let q_blocks_nsp = (q_blocks + q_split - 1) / if q_split != 0 { q_split } else { 1 };
                let cost = q_blocks_nsp * (c_q_fixed + kv_blocks * c_iter_actual);
                let mn = br * bc;
                if cost < best_cost || (cost == best_cost && mn > best_mn) {
                    best_cost = cost;
                    best_mn = mn;
                    best_br = br;
                    best_bc = bc;
                }
                break;
            }
            if bc < bc_unit * 2 {
                break;
            }
            bc -= bc_unit;
        }
        if br == br_unit {
            break;
        }
        br -= br_unit;
    }
    if best_br == 0 || best_bc == 0 {
        return false;
    }
    p.br = best_br;
    p.bc = best_bc;
    true
}

fn hvx_fa_vtcm_usage(q_type: u32, dk: u64, dv: u64, n_heads: u64, n_hvx: u64, has_mask: bool, has_sinks: bool, has_bias: bool, n_bins: u64, bias_es: u64) -> u64 {
    let size_q_row_padded = round_up(htp_row_bytes(q_type, dk as u32), 128);
    let size_k_row_padded = round_up(dk * 2, 128);
    let size_v_row_padded = round_up(dv * 2, 128);
    let size_q_block = size_q_row_padded * FA_HVX_G_MAX;
    let size_k_block = size_k_row_padded * FA_HVX_BLOCK_SIZE;
    let size_v_block = size_v_row_padded * FA_HVX_BLOCK_SIZE;
    let size_m_block = round_up(FA_HVX_BLOCK_SIZE * 2, 128);
    let size_vkq_acc = round_up(dv * 4, 256) * FA_HVX_G_MAX;
    let size_sinks = round_up(n_heads * 4, 128);
    let size_bias_row = round_up(n_bins * bias_es, 128);
    let size_bias_tab = size_bias_row * FA_HVX_G_MAX;
    let size_bias_idx = 2 * FA_HVX_BLOCK_SIZE * 4;
    let size_bias_scr = 2 * 128;

    let mut off = 0u64;
    off += size_q_block * n_hvx;
    off += size_k_block * 2 * n_hvx;
    off += size_v_block * 2 * n_hvx;
    if has_mask {
        off += size_m_block * HVX_FA_DMA_CACHE_SIZE * n_hvx;
    }
    off += size_vkq_acc * n_hvx;
    if has_sinks {
        off += size_sinks;
    }
    if has_bias {
        off += size_bias_tab * n_hvx;
        off += size_bias_idx * n_hvx;
        off += size_bias_scr * n_hvx;
    }
    off
}

fn fa_hmx_eligible(q: &T, k: &T, v: &T) -> bool {
    if N_HMX == 0 || OPT_FA_SELECT < 2 {
        return false;
    }
    if (k.ty != HTP_TYPE_F16 && k.ty != HTP_TYPE_Q8_0) || (v.ty != HTP_TYPE_F16 && v.ty != HTP_TYPE_Q8_0) {
        return false;
    }
    let dk = q.ne[0] as u32;
    let dv = v.ne[0] as u32;
    if dk % 8 != 0 || dv % 8 != 0 {
        return false;
    }
    if OPT_FA_SELECT >= 4 {
        return true;
    }
    let m = q.ne[1] as u32;
    if m > 1 {
        return true;
    }
    let n_hvx = N_HVX;
    let n_head = q.ne[2] as u32;
    let n_kv_heads = k.ne[2] as u32;
    let g = if n_kv_heads > 0 { n_head / n_kv_heads } else { 1 };
    let s = k.ne[1] as u32;
    let total_threads = n_hvx * MDEV;
    if dk > 256 || dv > 256 {
        return true;
    }
    if k.ty == HTP_TYPE_Q8_0 || v.ty == HTP_TYPE_Q8_0 {
        return false;
    }
    if dk == 256 && n_kv_heads < total_threads {
        return true;
    }
    let is_tile_aligned = g > 0 && 32 % g == 0;
    if !is_tile_aligned {
        if n_hvx >= 6 {
            return false;
        }
        return s >= 1024;
    }
    let s_cross = if dk == 256 {
        4096
    } else if dk <= 64 {
        if n_hvx >= 8 {
            2048
        } else if n_hvx >= 6 {
            768
        } else {
            512
        }
    } else if n_hvx >= 8 {
        1024
    } else {
        512
    };
    s >= s_cross
}

#[repr(C)]
#[derive(Default)]
struct FaKp {
    kernel_type: u8,
    flags: u8,
    n_hvx: u8,
    br: u16,
    bc: u16,
    n_kv_blocks: u16,
    g: u16,
    n_bins: u32,
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
    vtcm_size: u32,
    m0: f32,
    m1: f32,
    n_head_log2: u32,
    src3_div2: Fastdiv,
    src3_div3: Fastdiv,
    broadcast_rk2: Fastdiv,
    broadcast_rk3: Fastdiv,
    broadcast_rv2: Fastdiv,
    broadcast_rv3: Fastdiv,
    u: [u8; 28],
}

fn solve_flash_attn(op: &Op) -> Option<[i32; HTP_OP_MAX_KERN_PARAMS]> {
    if OPT_FA_SELECT < 1 {
        return None;
    }
    let q = op.src.first().copied()?;
    let k = op.src.get(1).copied()?;
    let v = op.src.get(2).copied()?;
    let mask = op.src.get(3).copied();
    let sinks = op.src.get(4).copied();
    let dst = op.dst;
    if op.src.get(5).is_some() {
        return None; // K/V 行表不支持
    }
    // 无 indexed bias（src[6]/src[7] 在 kpgen 里不存在）
    let has_bias = false;

    if (q.ty != HTP_TYPE_F16 && q.ty != HTP_TYPE_F32)
        || (k.ty != HTP_TYPE_F16 && k.ty != HTP_TYPE_Q8_0)
        || (v.ty != HTP_TYPE_F16 && v.ty != HTP_TYPE_Q8_0)
    {
        return None;
    }
    if let Some(m) = mask {
        if m.ty != HTP_TYPE_F16 {
            return None;
        }
    }
    if let Some(s) = sinks {
        if s.ty != HTP_TYPE_F32 {
            return None;
        }
    }
    if dst.ty != HTP_TYPE_F32 && dst.ty != HTP_TYPE_F16 {
        return None;
    }

    let n_bins = 0u32;
    let bias_f32 = false;
    let n_hvx = N_HVX;
    let vtcm_size = vtcm_usable();

    let dk = q.ne[0];
    let neq1 = q.ne[1];
    let neq2 = q.ne[2];
    let nek1 = k.ne[1];
    let dv = v.ne[0];
    let n_kv_heads = k.ne[2];
    let g_f = neq2 / n_kv_heads;

    let scale_in = f32::from_le_bytes(op.params[0].to_le_bytes());
    let max_bias = f32::from_le_bytes(op.params[1].to_le_bytes());
    let logit_softcap = f32::from_le_bytes(op.params[2].to_le_bytes());
    let mut scale = scale_in;
    if logit_softcap != 0.0 {
        scale /= logit_softcap;
    }

    let mut kp: FaKp = zeroed();
    kp.scale = scale;
    kp.max_bias = max_bias;
    kp.logit_softcap = logit_softcap;
    kp.flags = if OPT_FA_SPLIT != 0 { FA_FLAG_HEAD_SPLIT } else { 0 };
    kp.g = g_f as u16;
    kp.n_bins = n_bins;
    if has_bias {
        kp.flags |= FA_FLAG_INDEXED_BIAS;
        if bias_f32 {
            kp.flags |= FA_FLAG_BIAS_F32;
        }
    }

    // team-split 只在 mdev_count > 1 时可能发生（本项目 mdev = 1）
    let n_head = neq2 as u32;
    kp.n_head_log2 = 1u32 << ((n_head as f32).log2().floor() as u32);
    kp.m0 = 2.0f32.powf(-max_bias / kp.n_head_log2 as f32);
    kp.m1 = 2.0f32.powf(-(max_bias / 2.0) / kp.n_head_log2 as f32);
    kp.broadcast_rk2 = init_fastdiv((q.ne[2] / k.ne[2]) as u32);
    kp.broadcast_rk3 = init_fastdiv((q.ne[3] / k.ne[3]) as u32);
    kp.broadcast_rv2 = init_fastdiv((q.ne[2] / v.ne[2]) as u32);
    kp.broadcast_rv3 = init_fastdiv((q.ne[3] / v.ne[3]) as u32);

    let fa_team_size = 1u64;

    if fa_hmx_eligible(q, k, v) {
        let dk_pad = round_up(dk as u64, 64) as u32;
        let dv_pad = round_up(dv as u64, 64) as u32;
        let use_w8a8 = OPT_FA_SELECT >= 3
            && k.ty == HTP_TYPE_Q8_0
            && v.ty == HTP_TYPE_Q8_0
            && dk % 32 == 0
            && dv % 32 == 0
            && dk <= 768;
        let has_mask = mask.is_some();
        let mask_broadcast = mask.map(|m| m.ne[2] == 1).unwrap_or(false);

        let mut lp = HmxFaLp {
            kernel_type: if use_w8a8 { FA_KERNEL_HMX_W8A8 } else { FA_KERNEL_HMX_F16 },
            q_type: q.ty,
            gqa_factor: g_f as u64,
            dk: dk_pad as u64,
            dv: dv_pad as u64,
            n_hvx: n_hvx as u64,
            n_heads: n_head as u64,
            has_mask,
            mask_broadcast,
            has_sinks: sinks.is_some(),
            has_bias,
            n_bins: n_bins as u64,
            bias_es: if bias_f32 { 4 } else { 2 },
            ..Default::default()
        };
        if hmx_find_chunk_size(&mut lp, neq1 as u64, nek1 as u64, vtcm_size, fa_team_size) {
            let n_kv_blocks = (nek1 as u64 + lp.bc - 1) / lp.bc;
            if n_kv_blocks <= FA_MAX_KV_BLOCKS as u64 {
                kp.kernel_type = lp.kernel_type;
                if logit_softcap == 0.0 {
                    kp.scale = scale * core::f32::consts::LOG2_E;
                    kp.logit_softcap = 0.0;
                } else {
                    kp.scale = scale;
                    kp.logit_softcap = logit_softcap * core::f32::consts::LOG2_E;
                }
                kp.br = lp.br as u16;
                kp.bc = lp.bc as u16;
                kp.n_kv_blocks = n_kv_blocks as u16;
                kp.n_hvx = if fa_use_multi_thread(kp.n_kv_blocks as u32, n_hvx, neq1 as u32) {
                    n_hvx as u8
                } else {
                    1
                };
                let grow = if use_w8a8 { HMX_W8A8_ACT_TILE_N_ROWS } else { HMX_FP16_TILE_N_ROWS };
                let g_br = align_up(g_f as u64 * lp.br, grow) as u32;
                let mut u = [0u8; 28];
                u[0..4].copy_from_slice(&g_br.to_le_bytes());
                let div_g = init_fastdiv(g_f as u32);
                u[4..8].copy_from_slice(&div_g.mp.to_le_bytes());
                u[8..12].copy_from_slice(&div_g.l.to_le_bytes());
                kp.u = u;
                if mask_broadcast {
                    kp.flags |= FA_FLAG_MASK_BCAST;
                }
                let pipeline = kp.n_kv_blocks >= 3 && n_hvx >= 2 && (!has_mask || mask_broadcast);
                if pipeline {
                    kp.flags |= FA_FLAG_PIPELINE;
                }
                lp.n_hvx = kp.n_hvx as u64;
                lp.pipeline = pipeline;
                kp.vtcm_size = hmx_fa_vtcm_usage(&lp) as u32;
                if let Some(m) = mask {
                    kp.src3_div2 = init_fastdiv(m.ne[2] as u32);
                    kp.src3_div3 = init_fastdiv(m.ne[3] as u32);
                }
                return Some(pack(&kp));
            }
        }
    }

    let n_kv_blocks = (k.ne[1] as u64 + 64 - 1) / 64;
    if n_kv_blocks > FA_MAX_KV_BLOCKS as u64 || n_head > 512 {
        return None;
    }
    kp.kernel_type = FA_KERNEL_HVX;
    kp.br = 1;
    kp.bc = 64;
    kp.n_kv_blocks = n_kv_blocks as u16;
    kp.n_hvx = n_hvx as u8;

    let size_q_row_padded = round_up(htp_row_bytes(q.ty, q.ne[0] as u32), 128);
    let size_k_row_padded = round_up(k.ne[0] as u64 * 2, 128);
    let size_v_row_padded = round_up(v.ne[0] as u64 * 2, 128);

    let vtcm = hvx_fa_vtcm_usage(
        q.ty,
        dk as u64,
        dv as u64,
        n_head as u64,
        n_hvx as u64,
        mask.is_some(),
        sinks.is_some(),
        has_bias,
        n_bins as u64,
        if bias_f32 { 4 } else { 2 },
    );
    if vtcm > vtcm_size {
        return None;
    }
    kp.vtcm_size = vtcm as u32;

    let mut u = [0u8; 28];
    u[0..4].copy_from_slice(&(size_q_row_padded as u32).to_le_bytes());
    u[4..8].copy_from_slice(&(size_k_row_padded as u32).to_le_bytes());
    u[8..12].copy_from_slice(&(size_v_row_padded as u32).to_le_bytes());
    let d21 = init_fastdiv((q.ne[2] * q.ne[1]) as u32);
    let d1 = init_fastdiv(q.ne[1] as u32);
    u[12..16].copy_from_slice(&d21.mp.to_le_bytes());
    u[16..20].copy_from_slice(&d21.l.to_le_bytes());
    u[20..24].copy_from_slice(&d1.mp.to_le_bytes());
    u[24..28].copy_from_slice(&d1.l.to_le_bytes());
    kp.u = u;
    if let Some(m) = mask {
        kp.src3_div2 = init_fastdiv(m.ne[2] as u32);
        kp.src3_div3 = init_fastdiv(m.ne[3] as u32);
    }
    Some(pack(&kp))
}


// ---------------------------------------------------------------- mm 族（matmul / mmnx / mmnx_glu）

const MM_KERNEL_UNSUPPORTED: u8 = 0;
const MM_KERNEL_HMX_F16_2D: u8 = 1;
const MM_KERNEL_HMX_F16_BATCHED: u8 = 2;
const MM_KERNEL_HMX_W8A8_2D: u8 = 3;
const MM_KERNEL_HMX_W8A8_BATCHED: u8 = 4;
const MM_KERNEL_HVX_F16_F16_VTCM: u8 = 5;
const MM_KERNEL_HVX_F32_F32_VTCM: u8 = 6;
const MM_KERNEL_HVX_BF16_F32_VTCM: u8 = 7;
const MM_KERNEL_HVX_QUANT_ROW: u8 = 8;
const MM_KERNEL_HVX_QUANT_BLOCK: u8 = 9;
const MM_KERNEL_HVX_SMALLK: u8 = 10;

const MM_FLAG_PIPELINE: u8 = 1 << 0;
const MM_FLAG_FWHT: u8 = 1 << 1;
const MM_FLAG_GROUPED: u8 = 1 << 2;
const MM_FLAG_SWAP: u8 = 1 << 3;
const MM_FLAG_PAD_K: u8 = 1 << 4;

const MM_HMX_TILE_N_COLS: u64 = 32;
const MM_HMX_TILE_N_ROWS: u64 = 32;
const MM_HMX_TILE_SIZE: u64 = 2048;
const MM_HMX_MIN_NROWS: u32 = 4;
const MM_HMX_W8A8_KGROUP: u64 = 2048;
const MM_ACT_BLOCK_K: u64 = 128;
const MM_ACT_TILE_SIZE_Q8_0: u64 = 1152;
const MM_ACT_TILE_SIZE_Q8_1: u64 = 1280;
const MM_ACT_TILE_SIZE_F16: u64 = 2048;
const MM_DMA_ACT_ROWS_PER_STEP: u64 = 2;
const MM_DMA_ACT_MULTIPLIER: u64 = 2 * MM_DMA_ACT_ROWS_PER_STEP;
const MM_HMX_COST_W_DEQUANT: u64 = 3;
const MM_HMX_COST_A_CONVERT: u64 = 2;
const MM_SMALLK_MAX_K: i64 = 8;
const MM_SMALLK_MAX_Q: i64 = 4;
const MM_SMALLK_MAX_CB: u32 = 512;
const MM_SMALLK_MIN_N: i64 = 32;
const IQ2XXS_LUT_BYTES: u64 = 8576;

// 会话口径
const OPT_MM_SELECT: i32 = 2;
const OPT_MM_FWHT: i32 = 0;

fn mm_kernel_is_hmx_w8a8(kt: u8) -> bool {
    kt == MM_KERNEL_HMX_W8A8_2D || kt == MM_KERNEL_HMX_W8A8_BATCHED
}
fn mm_kernel_is_hmx_2d(kt: u8) -> bool {
    kt == MM_KERNEL_HMX_F16_2D || kt == MM_KERNEL_HMX_W8A8_2D
}

#[repr(C)]
#[derive(Default)]
struct MmKp {
    kernel_type: u8,
    flags: u8,
    glu_op: u8,
    norm_w_idx: u8,
    n_hmx: u8,
    n_hvx: u8,
    n_act_hvx: u8,
    n_prefetch: u8,
    n_weights: u8,
    scale_mask: u8,
    scale_mode: u16,
    m_chunk: u32,
    n_chunk: u32,
    tile_size: u32,
    aligned_tile_size: u32,
    act_row_size: u32,
    vtcm_size: u32,
    vtcm_bias_size: u32,
    vtcm_scale_size: u32,
    hmx_n_groups: u32,
    div_ne12_ne1: Fastdiv,
    div_ne1: Fastdiv,
    div_r2: Fastdiv,
    div_r3: Fastdiv,
    div_ne12: Fastdiv,
    div_n_act_hvx: Fastdiv,
    div_ne00_padded: Fastdiv,
    div_hmx_n_groups: Fastdiv,
    div_n_k_tiles: Fastdiv,
    norm_eps: f32,
    vtcm_wtype: u8,
    norm_glu_op: u8,
}

fn mm_tiled_weight_type(wtype: u32) -> u32 {
    if wtype == HTP_TYPE_F32 || wtype == HTP_TYPE_BF16 {
        HTP_TYPE_F16
    } else {
        wtype
    }
}

fn mm_weight_has_offset(wtype: u32) -> bool {
    matches!(wtype, 3 | 12 | 13 | 10 | 42 | 7)
}

fn mm_get_hvx_act_format(wtype: u32) -> u8 {
    let w = mm_tiled_weight_type(wtype);
    if w == HTP_TYPE_F16 || w == 43 {
        return 0; // F16
    }
    if w == 10 {
        return 1; // Q8_1_S16 (Q2_K)
    }
    if mm_weight_has_offset(w) {
        return 2; // Q8_1
    }
    3 // Q8_0
}

fn mm_hvx_is_packed_tile_type(wtype: u32) -> bool {
    matches!(wtype, 2 | 20 | 23 | 8)
}

fn mm_hvx_use_packed_tiles(wtype: u32, k: u32) -> bool {
    if !mm_hvx_is_packed_tile_type(wtype) {
        return false;
    }
    let tk = htp_tile_k(wtype);
    (k & (2 * tk - 1)) == 0
}

fn mm_hvx_aligned_tile_size(wtype: u32, k: u32) -> u64 {
    if mm_hvx_use_packed_tiles(wtype, k) {
        htp_tile_size(wtype)
    } else {
        htp_tile_padded_size(wtype)
    }
}

fn mm_tiled_raw_bytes_per_col_tile(wtype: u32, k: u32) -> u64 {
    let wtype = mm_tiled_weight_type(wtype);
    let tk = htp_tile_k(wtype);
    if tk == 0 {
        0
    } else {
        ((k + tk - 1) / tk) as u64 * htp_tile_padded_size(wtype)
    }
}

fn mm_hvx_tiled_raw_bytes_per_col_tile(wtype: u32, k: u32) -> u64 {
    let wtype = mm_tiled_weight_type(wtype);
    let tk = htp_tile_k(wtype);
    if tk == 0 {
        0
    } else {
        ((k + tk - 1) / tk) as u64 * mm_hvx_aligned_tile_size(wtype, k)
    }
}

fn mm_tiled_act_row_size(wtype: u32, ne: u32) -> u64 {
    let ne_padded = round_up(ne as u64, MM_ACT_BLOCK_K);
    let nb_32 = ne_padded / 32;
    match mm_get_hvx_act_format(wtype) {
        0 => nb_32 * MM_ACT_TILE_SIZE_F16,
        1 | 2 => nb_32 * MM_ACT_TILE_SIZE_Q8_1,
        _ => nb_32 * MM_ACT_TILE_SIZE_Q8_0,
    }
}

fn mm_act_raw_row_size(ne: u32, act_elem_size: u64) -> u64 {
    round_up(ne as u64, MM_ACT_BLOCK_K) * act_elem_size
}

fn mm_round_up(n: u64, m: u64) -> u64 {
    ((n + m - 1) / m) * m
}

fn mm_hmx_pipeline(m: u32) -> bool {
    m > MM_HMX_MIN_NROWS
}

fn mm_hmx_lut_bytes(wtype: u32) -> u64 {
    if wtype == 16 {
        align_up(IQ2XXS_LUT_BYTES, MM_HMX_TILE_SIZE)
    } else {
        0
    }
}

fn mm_hmx_get_2d_overhead(wtype: u32, pipeline: bool, is_matmul_id: bool) -> u64 {
    let num_regions = if pipeline {
        8
    } else if is_matmul_id {
        4
    } else {
        6
    };
    num_regions * MM_HMX_TILE_SIZE + 256 + mm_hmx_lut_bytes(wtype)
}

fn mm_hmx_get_batched_overhead() -> u64 {
    5 * MM_HMX_TILE_SIZE + 256
}

fn mm_fused_norm_vtcm_bytes(k: u32) -> u64 {
    align_up(k as u64 * 4, 128)
}

fn mm_needs_scale(ty: u32) -> bool {
    ty == 40 || ty == 43
}

fn mm_is_hmx_w8a8_weight_type(wtype: u32) -> bool {
    matches!(wtype, 2 | 8 | 20 | 39 | 6 | 41 | 42 | 40 | 11 | 14 | 16 | 3 | 12 | 7 | 13 | 10 | 43 | 23)
}

/// 2D 块代价（ex 版）
fn mm_hmx_get_2d_chunk_costs_ex(
    kernel_type: u8,
    wtype: u32,
    k: u32,
    pipeline: bool,
    aligned_tile_size: u64,
) -> (u64, u64, u64) {
    let is_quant = wtype != HTP_TYPE_F16 && wtype != HTP_TYPE_F32 && wtype != HTP_TYPE_BF16;
    let row_stride = htp_row_bytes(wtype, k);
    let n_weight_tiles = (k / htp_tile_k(wtype)) as u64;
    let qweight_row_stride = if is_quant { (n_weight_tiles * aligned_tile_size) / 32 } else { 0 };
    let mult = if pipeline { 2 } else { 1 };

    if mm_kernel_is_hmx_w8a8(kernel_type) {
        let n_groups = (k as u64 + MM_HMX_W8A8_KGROUP - 1) / MM_HMX_W8A8_KGROUP;
        let w_unpacked_per_n = k as u64 + n_groups * 20;
        let per_n = mult * (if is_quant { qweight_row_stride } else { row_stride } + w_unpacked_per_n);
        let per_m = k as u64 + n_groups * 4;
        let per_mn = mult * n_groups * 2;
        return (per_n, per_m, per_mn);
    }
    let vec_dot_size = k as u64 * 2;
    let per_n = mult * if is_quant { qweight_row_stride } else { row_stride }
        + if pipeline { 2 * vec_dot_size } else { vec_dot_size };
    let per_m = vec_dot_size;
    let per_mn = mult * 2;
    (per_n, per_m, per_mn)
}

fn mm_hmx_get_batched_chunk_costs(k: u32, group_size: u32) -> (u64, u64, u64) {
    let vec_dot_size = k as u64 * 2;
    (3 * vec_dot_size, group_size as u64 * vec_dot_size, 2)
}

/// htp_mm_hmx_compute_chunks
fn mm_hmx_compute_chunks(
    vtcm_total: u64,
    overhead: u64,
    per_n_cost: u64,
    per_m_cost: u64,
    per_mn_cost: u64,
    m: u64,
    n: u64,
    m_align: u64,
    m_block_cost: u64,
    n_block_cost: u64,
) -> Option<(u64, u64, u64)> {
    if m == 0 || n == 0 || m_align == 0 || vtcm_total <= overhead {
        return None;
    }
    if per_n_cost == 0 || per_m_cost == 0 || per_mn_cost == 0 {
        return None;
    }
    let usable = vtcm_total - overhead;
    let mut best_cost = u64::MAX;
    let mut best_tail_waste = u64::MAX;
    let mut best_mn = 0u64;
    let (mut best_m, mut best_n) = (0u64, 0u64);

    let max_nc_budget = usable / per_n_cost;
    let n_max = align_down(n.min(max_nc_budget), MM_HMX_TILE_N_COLS);
    let mut nc = n_max;
    while nc >= MM_HMX_TILE_N_COLS {
        let n_fixed = nc.checked_mul(per_n_cost);
        if let Some(n_fixed) = n_fixed {
            if n_fixed < usable {
                if let Some(ncmn) = nc.checked_mul(per_mn_cost) {
                    if let Some(mc_denom) = per_m_cost.checked_add(ncmn) {
                        if mc_denom != 0 {
                            let remain = usable - n_fixed;
                            let mut mc = align_down(remain / mc_denom, m_align);
                            mc = mc.min(m);
                            if mc != 0 {
                                let mblocks = m.div_ceil(mc);
                                let nblocks = n.div_ceil(nc);
                                let cost = mblocks * m_block_cost + nblocks * n_block_cost;
                                let rem = n % nc;
                                let tail_waste = if rem == 0 { 0 } else { nc - rem };
                                let mn = mc * nc;
                                if cost < best_cost
                                    || (cost == best_cost && tail_waste < best_tail_waste)
                                    || (cost == best_cost && tail_waste == best_tail_waste && mn > best_mn)
                                {
                                    best_cost = cost;
                                    best_tail_waste = tail_waste;
                                    best_mn = mn;
                                    best_m = mc;
                                    best_n = nc;
                                }
                            }
                        }
                    }
                }
            }
        }
        if nc == MM_HMX_TILE_N_COLS {
            break;
        }
        nc -= MM_HMX_TILE_N_COLS;
    }
    if best_m == 0 || best_n == 0 {
        return None;
    }
    let t0 = best_n.checked_mul(per_n_cost)?;
    let t1 = best_m.checked_mul(per_m_cost)?;
    let mn = best_m.checked_mul(best_n)?;
    let t2 = mn.checked_mul(per_mn_cost)?;
    let total = t0.checked_add(t1)?.checked_add(t2)?.checked_add(overhead)?;
    Some((best_m, best_n, total))
}

/// htp_mm_hmx_vtcm_layout_build_core 的 total_bytes（非 w8a8 直接走 F16/BATCHED 分支）
#[allow(clippy::too_many_arguments)]
fn mm_hmx_vtcm_total(
    kernel_type: u8,
    wtype: u32,
    k: u32,
    mc: u64,
    nc: u64,
    group_size: u32,
    pipeline: bool,
    act_hvx: u32,
    aligned_tile_size: u64,
    bias_size: u64,
    res_in_elem_size: u64,
    res_out_elem_size: u64,
    is_glu: bool,
    scale_size: u64,
    norm_size: u64,
) -> u64 {
    if kernel_type == MM_KERNEL_HMX_F16_BATCHED {
        let vec_dot_size = k as u64 * 2;
        let act_head_stride = mc * k as u64;
        let weight_area_size = align_up(nc * vec_dot_size, MM_HMX_TILE_SIZE);
        let activation_area_size = align_up(group_size as u64 * act_head_stride * 2, MM_HMX_TILE_SIZE);
        let output_area_size = align_up(group_size as u64 * mc * nc * 2, MM_HMX_TILE_SIZE);
        let scratch_area_size = align_up(nc * vec_dot_size, MM_HMX_TILE_SIZE);
        let res_out_size = if res_out_elem_size > 0 {
            align_up(mc * align_up(nc * res_out_elem_size, 128), MM_HMX_TILE_SIZE)
        } else {
            0
        };
        let min_f32_size = align_up(act_hvx as u64 * MM_DMA_ACT_MULTIPLIER * k as u64 * 4, 128);

        let mut off_group_a = 0u64;
        off_group_a += activation_area_size;
        off_group_a += MM_HMX_TILE_SIZE; // off_scales
        if bias_size > 0 {
            off_group_a += align_up(bias_size, MM_HMX_TILE_SIZE);
        }
        let mut b = 0u64;
        b += weight_area_size; // off_weight[0]
        b += output_area_size; // off_dst[0]
        b += scratch_area_size * 2; // off_scratch[0], [1]
        if res_out_size > 0 {
            b += res_out_size;
        }
        let group_b_size = b;
        let max_f32_size = act_hvx as u64 * 64 * k as u64 * 4;
        let act_f32_size = align_up(max_f32_size.min(min_f32_size.max(group_b_size)), 128);
        let group_c_size = act_f32_size;
        return off_group_a + group_b_size.max(group_c_size);
    }

    // F16_2D（w8a8 在本项目不出：opt_mm_select = 2）
    let is_quant = wtype != HTP_TYPE_F16 && wtype != HTP_TYPE_F32 && wtype != HTP_TYPE_BF16;
    let row_stride = htp_row_bytes(wtype, k);
    let n_weight_tiles = (k / htp_tile_k(wtype)) as u64;
    let min_f32_size = align_up(act_hvx as u64 * MM_DMA_ACT_MULTIPLIER * k as u64 * 4, 128);
    let weight_area_size = if is_quant {
        align_up((nc / 32) * n_weight_tiles * aligned_tile_size, MM_HMX_TILE_SIZE)
    } else {
        align_up(nc * row_stride, MM_HMX_TILE_SIZE)
    };
    let vec_dot_size = k as u64 * 2;
    let act_area_size = align_up(mc * vec_dot_size, MM_HMX_TILE_SIZE);
    let output_area_size = align_up(mc * nc * 2, MM_HMX_TILE_SIZE);
    let scratch0_size = align_up(nc * vec_dot_size, MM_HMX_TILE_SIZE);
    let scratch1_size = if pipeline { scratch0_size } else { 0 };
    let res_in_size = if pipeline && res_in_elem_size > 0 {
        align_up(mc * align_up(nc * res_in_elem_size, 128), MM_HMX_TILE_SIZE)
    } else {
        0
    };
    let res_out_size = if res_out_elem_size > 0 {
        align_up(mc * align_up(nc * res_out_elem_size, 128), MM_HMX_TILE_SIZE)
    } else {
        0
    };

    let mut off_group_a = 0u64;
    off_group_a += MM_HMX_TILE_SIZE; // off_scales (!is_w8a8)
    off_group_a += act_area_size;
    if bias_size > 0 {
        off_group_a += align_up(bias_size, MM_HMX_TILE_SIZE);
    }
    if scale_size > 0 {
        off_group_a += align_up(scale_size, MM_HMX_TILE_SIZE);
    }
    if norm_size > 0 {
        off_group_a += align_up(norm_size, MM_HMX_TILE_SIZE);
    }

    let mut b = 0u64;
    b += weight_area_size;
    if pipeline {
        b += weight_area_size;
    }
    let off_after_weights = b;
    b += output_area_size; // dst[0]
    b += scratch0_size;
    b += scratch1_size;
    if pipeline {
        b += output_area_size;
    }
    if is_glu {
        b += output_area_size;
        if pipeline {
            b += output_area_size;
        }
    }
    // wt_scales_gate/up：非 w8a8 时 wt_scales_bytes = 0 → 不占空间
    if res_in_size > 0 {
        b += res_in_size * 2;
    }
    if res_out_size > 0 {
        b += res_out_size;
    }
    if pipeline && res_out_size > 0 {
        b += res_out_size;
    }
    let group_b_size = b;

    let max_f32_size = act_hvx as u64 * 64 * k as u64 * 4;
    let avail_after_w = b - off_after_weights;
    let act_f32_size;
    let group_c_size;
    if avail_after_w >= min_f32_size {
        act_f32_size = align_down(max_f32_size.min(avail_after_w), 128);
        group_c_size = group_b_size;
    } else {
        act_f32_size = align_up(max_f32_size.min(min_f32_size.max(group_b_size)), 128);
        group_c_size = act_f32_size;
    }
    let _ = act_f32_size;
    let mut off = off_group_a + group_b_size.max(group_c_size);
    let lut = mm_hmx_lut_bytes(wtype);
    if lut > 0 {
        off += lut;
    }
    off
}

/// htp_mm_hmx_solve_2d_params_core（w8a8 关掉：opt_mm_select = 2）
#[allow(clippy::too_many_arguments)]
fn mm_hmx_solve_2d_params_core(
    kernel_type: u8,
    wtype: u32,
    k: u32,
    m_id_rows: u32,
    ne01_padded: u32,
    ne11_padded: u32,
    m_for_cost: u32,
    n_hvx: i32,
    pipeline: bool,
    is_matmul_id: bool,
    aligned_tile_size: u64,
    bias_size: u64,
    scale_size: u64,
    norm_size: u64,
    res_in_elem_size: u64,
    res_out_elem_size: u64,
    is_glu: bool,
    vtcm_budget: u64,
) -> Option<(u64, u64, i32, u64)> {
    let is_w8a8 = mm_kernel_is_hmx_w8a8(kernel_type);
    let m_align = if is_w8a8 { 64u64 } else { MM_HMX_TILE_N_ROWS };
    let n_total = align_up(ne01_padded as u64, MM_HMX_TILE_N_COLS);
    let m_target = if is_matmul_id {
        align_up(m_id_rows as u64, m_align)
    } else {
        align_up(ne11_padded as u64, m_align)
    };
    let m_rows = if m_for_cost > 0 { m_for_cost as u64 } else { m_target };
    if m_target == 0 || n_total == 0 {
        return None;
    }

    let (mut per_n, mut per_m, mut per_mn) =
        mm_hmx_get_2d_chunk_costs_ex(kernel_type, wtype, k, pipeline, aligned_tile_size);
    if is_glu {
        let n_groups = (k as u64 + MM_HMX_W8A8_KGROUP - 1) / MM_HMX_W8A8_KGROUP;
        per_mn += if pipeline { 2 } else { 1 } * if is_w8a8 { n_groups * 2 } else { 2 };
    }
    per_mn += if pipeline { 2 } else { 1 } * res_out_elem_size + if pipeline { 2 * res_in_elem_size } else { 0 };
    let _ = (&mut per_n, &mut per_m);
    let base_overhead = mm_hmx_get_2d_overhead(wtype, pipeline, is_matmul_id)
        + if is_w8a8 { MM_HMX_TILE_SIZE + if pipeline { 2 } else { 1 } * 768 } else { 0 }
        + if is_glu && is_w8a8 { (if pipeline { 4 } else { 2 }) * MM_HMX_TILE_SIZE } else { 0 }
        + if bias_size > 0 { align_up(bias_size, MM_HMX_TILE_SIZE) } else { 0 }
        + if scale_size > 0 { align_up(scale_size, MM_HMX_TILE_SIZE) } else { 0 }
        + if norm_size > 0 { align_up(norm_size, MM_HMX_TILE_SIZE) } else { 0 };
    if vtcm_budget <= base_overhead || per_n == 0 || per_m == 0 || per_mn == 0 {
        return None;
    }
    let usable = vtcm_budget - base_overhead;
    let min_par_nc = if n_hvx > 0 { n_hvx as u64 } else { 1 } * MM_HMX_TILE_N_COLS;
    let mut nc_cap = n_total;
    if pipeline {
        if n_total >= 4 * min_par_nc {
            nc_cap = align_down(n_total / 4, MM_HMX_TILE_N_COLS);
        } else if n_total >= 2 * min_par_nc {
            nc_cap = align_down(n_total / 2, MM_HMX_TILE_N_COLS);
        }
        if nc_cap > 512 && min_par_nc <= 512 {
            nc_cap = 512;
        }
    }
    let nc_hi = align_down(nc_cap.min(usable / per_n), MM_HMX_TILE_N_COLS);
    if nc_hi < MM_HMX_TILE_N_COLS {
        return None;
    }
    let min_nc_pref = if n_total >= 2 * MM_HMX_TILE_N_COLS && nc_hi >= 2 * MM_HMX_TILE_N_COLS {
        2 * MM_HMX_TILE_N_COLS
    } else {
        MM_HMX_TILE_N_COLS
    };

    let mut best_mblocks = u64::MAX;
    let mut best_ncost = u64::MAX;
    let mut best_act_hvx = 0i32;
    let mut best_mc = 0u64;
    let mut best_nc = 0u64;
    let mut best_vtcm_size = 0u64;

    let mut act_hvx = n_hvx;
    while act_hvx >= 1 {
        let layout_act_hvx = act_hvx as u32;
        let mut nc = nc_hi;
        while nc >= MM_HMX_TILE_N_COLS {
            if nc < min_nc_pref && best_act_hvx > 0 {
                break;
            }
            let n_fixed = nc.checked_mul(per_n);
            let ok = match n_fixed {
                Some(nf) if nf < usable => match nc.checked_mul(per_mn).and_then(|v| per_m.checked_add(v)) {
                    Some(denom) if denom != 0 => Some(denom),
                    _ => None,
                },
                _ => None,
            };
            let Some(mc_denom) = ok else {
                if nc == MM_HMX_TILE_N_COLS {
                    break;
                }
                nc -= MM_HMX_TILE_N_COLS;
                continue;
            };
            let n_fixed = n_fixed.unwrap();
            let mut mc = align_down((usable - n_fixed) / mc_denom, m_align);
            mc = mc.min(m_target);
            while mc >= m_align {
                let mut exact = mm_hmx_vtcm_total(
                    kernel_type,
                    wtype,
                    k,
                    mc,
                    nc,
                    1,
                    pipeline,
                    layout_act_hvx,
                    aligned_tile_size,
                    bias_size,
                    res_in_elem_size,
                    res_out_elem_size,
                    is_glu,
                    scale_size,
                    norm_size,
                );
                if exact <= vtcm_budget {
                    let mblocks = m_rows.div_ceil(mc);
                    let mc_tight = if mblocks > 1 {
                        mc.min(align_up(m_rows.div_ceil(mblocks), m_align))
                    } else {
                        mc
                    };
                    if mc_tight != mc {
                        let exact_tight = mm_hmx_vtcm_total(
                            kernel_type,
                            wtype,
                            k,
                            mc_tight,
                            nc,
                            1,
                            pipeline,
                            layout_act_hvx,
                            aligned_tile_size,
                            bias_size,
                            res_in_elem_size,
                            res_out_elem_size,
                            is_glu,
                            scale_size,
                            norm_size,
                        );
                        if exact_tight <= vtcm_budget {
                            mc = mc_tight;
                            exact = exact_tight;
                        }
                    }
                    let nblocks = n_total.div_ceil(nc);
                    let col_tiles = nc / MM_HMX_TILE_N_COLS;
                    let hvx_cnt = if n_hvx > 0 { n_hvx as u64 } else { 1 };
                    let eff_nc = if col_tiles >= hvx_cnt {
                        col_tiles.div_ceil(hvx_cnt) * hvx_cnt * MM_HMX_TILE_N_COLS
                    } else {
                        nc
                    };
                    let pipe_tail = if pipeline {
                        if nblocks == 1 {
                            2 * eff_nc
                        } else {
                            eff_nc
                        }
                    } else {
                        0
                    };
                    let ncost = nblocks * eff_nc + pipe_tail + nblocks * MM_HMX_TILE_N_COLS;
                    let better = mblocks < best_mblocks
                        || (mblocks == best_mblocks && ncost < best_ncost)
                        || (mblocks == best_mblocks && ncost == best_ncost && act_hvx > best_act_hvx)
                        || (mblocks == best_mblocks
                            && ncost == best_ncost
                            && act_hvx == best_act_hvx
                            && nc < best_nc);
                    if better {
                        best_mblocks = mblocks;
                        best_ncost = ncost;
                        best_act_hvx = act_hvx;
                        best_mc = mc;
                        best_nc = nc;
                        best_vtcm_size = exact;
                    }
                    break;
                }
                if mc < m_align * 2 {
                    break;
                }
                mc -= m_align;
            }
            if (best_mblocks == 1 && best_nc >= n_total) || nc == MM_HMX_TILE_N_COLS {
                break;
            }
            nc -= MM_HMX_TILE_N_COLS;
        }
        if best_mblocks == 1 && (best_nc >= n_total || best_nc >= 128) {
            break;
        }
        act_hvx = if act_hvx == 1 { 0 } else { act_hvx / 2 };
    }

    if best_act_hvx > 0 {
        Some((best_mc, best_nc, best_act_hvx, best_vtcm_size))
    } else {
        None
    }
}

/// htp_mm_hmx_solve_batched_params
#[allow(clippy::too_many_arguments)]
fn mm_hmx_solve_batched_params(
    wtype: u32,
    k: u32,
    ne01_padded: u32,
    ne11: u32,
    group_size: u32,
    n_hvx: i32,
    pipeline: bool,
    bias_size: u64,
    res_out_elem_size: u64,
    vtcm_budget: u64,
) -> Option<(u64, u64, i32, u64)> {
    let mut best_mblocks = u64::MAX;
    let mut best_act_hvx = 0i32;
    let mut best = (0u64, 0u64, 0u64);
    let mut act_hvx = n_hvx;
    while act_hvx >= 1 {
        let group_overhead =
            mm_hmx_get_batched_overhead() + if bias_size > 0 { align_up(bias_size, MM_HMX_TILE_SIZE) } else { 0 };
        let (mut per_n, mut per_m, mut per_mn) = mm_hmx_get_batched_chunk_costs(k, group_size);
        per_mn += res_out_elem_size;
        let _ = (&mut per_n, &mut per_m);
        if let Some((mc, nc, _total)) = mm_hmx_compute_chunks(
            vtcm_budget,
            group_overhead,
            per_n,
            per_m,
            per_mn,
            align_up(ne11 as u64, 32),
            ne01_padded as u64,
            MM_HMX_TILE_N_ROWS,
            ne01_padded as u64 * MM_HMX_COST_W_DEQUANT,
            ne11 as u64 * MM_HMX_COST_A_CONVERT,
        ) {
            let exact = mm_hmx_vtcm_total(
                MM_KERNEL_HMX_F16_BATCHED,
                wtype,
                k,
                mc,
                nc,
                group_size,
                false,
                act_hvx as u32,
                0,
                bias_size,
                0,
                res_out_elem_size,
                false,
                0,
                0,
            );
            if exact <= vtcm_budget {
                let mblocks = (ne11 as u64).div_ceil(mc);
                if mblocks < best_mblocks || (mblocks == best_mblocks && act_hvx > best_act_hvx) {
                    best_mblocks = mblocks;
                    best_act_hvx = act_hvx;
                    best = (mc, nc, exact);
                }
            }
        }
        act_hvx = if act_hvx == 1 { 0 } else { act_hvx / 2 };
    }
    let _ = pipeline;
    if best_act_hvx > 0 {
        Some((best.0, best.1, best_act_hvx, best.2))
    } else {
        None
    }
}

// ---------------------------------------------------------------- mm 判据与 glue

fn mm_check_types(src0: &T, src1: &T, dst: &T) -> bool {
    if dst.ty != HTP_TYPE_F32 && dst.ty != HTP_TYPE_F16 {
        return false;
    }
    // ggml_prec_get_src(dst,1)：op 不是 MUL_MAT/MUL_MAT_ID → UNDEFINED，不会命中 F32/BF16
    if src1.ty != HTP_TYPE_F32 && src1.ty != HTP_TYPE_F16 {
        return false;
    }
    if src1.ne[2] < src0.ne[2]
        || src1.ne[3] < src0.ne[3]
        || src1.ne[2] % src0.ne[2] != 0
        || src1.ne[3] % src0.ne[3] != 0
    {
        return false;
    }
    match src0.ty {
        41 | 42 | 2 | 3 | 6 | 7 | 8 | 20 | 23 | 39 | 16 | 40 | 12 | 13 | 14 | 11 | 10 => {
            if !src0.is_contiguous() || src0.ne[2] < 0 {
                return false;
            }
            // ggml_is_permuted
            if src0.nb[0] > src0.nb[1] || src0.nb[1] > src0.nb[2] || src0.nb[2] > src0.nb[3] {
                return false;
            }
            src0.ne[0] % blck_size(src0.ty) as i64 == 0
        }
        43 => {
            if !src0.is_contiguous() {
                return false;
            }
            src0.ne[0] >= 32 && src0.ne[0] % 32 == 0 && src0.ne[3] == 1
        }
        HTP_TYPE_F32 | HTP_TYPE_F16 | HTP_TYPE_BF16 => src0.nb[1] >= src0.nb[0],
        _ => false,
    }
}

fn mm_flat_k_pad(src0: &T, is_batched: bool) -> bool {
    let is_tiled = (src0.flags & HTP_TENSOR_TILED) != 0;
    !is_batched
        && !is_tiled
        && (src0.ty == HTP_TYPE_F16 || src0.ty == HTP_TYPE_F32)
        && src0.nb[0] == type_size(src0.ty)
        && src0.ne[0] % (MM_HMX_TILE_N_COLS as i64) != 0
}

fn mm_is_hmx_eligible(src0: &T, src1: &T, is_batched: bool, flat_k_pad: bool) -> bool {
    if src1.ty != HTP_TYPE_F32 && src1.ty != HTP_TYPE_F16 {
        return false;
    }
    let ne00 = src0.ne[0];
    let ne11 = src1.ne[1];
    let wtype = src0.ty;
    if !is_tiled_weight_type(wtype) {
        return false;
    }
    if ne00 % (MM_HMX_TILE_N_COLS as i64) != 0 && !flat_k_pad {
        return false;
    }
    let is_tiled = (src0.flags & HTP_TENSOR_TILED) != 0;
    if is_quantized_weight_type(wtype) && !is_tiled {
        return false;
    }
    if is_batched && is_tiled {
        return false;
    }
    if src0.is_transposed() || src1.is_transposed() {
        return false;
    }
    let m = ne11;
    if m <= MM_HMX_MIN_NROWS as i64 {
        return false;
    }
    true
}

fn is_tiled_weight_type(wtype: u32) -> bool {
    matches!(
        wtype,
        2 | 3 | 6 | 7 | 8 | 10 | 11 | 12 | 13 | 14 | 16 | 20 | 23 | 39 | 40 | 41 | 42 | 43
    ) || mm_is_hmx_w8a8_weight_type(wtype)
        || wtype == HTP_TYPE_F16
        || wtype == HTP_TYPE_F32
        || wtype == HTP_TYPE_BF16
        || wtype == HTP_TYPE_I32
        || wtype == HTP_TYPE_I64
}

fn is_quantized_weight_type(wtype: u32) -> bool {
    !matches!(wtype, HTP_TYPE_F16 | HTP_TYPE_F32 | HTP_TYPE_BF16 | HTP_TYPE_I32 | HTP_TYPE_I64)
}

// ---------------------------------------------------------------- mm：HMX 求解

#[allow(clippy::too_many_arguments)]
fn mm_solve_hmx(
    src0: &T,
    act: &T,
    bias: Option<&T>,
    dst: &T,
    wtype: u32,
    ne00_padded: i64,
    ne01_padded: i64,
    ne02: i64,
    ne11: i64,
    ne12: i64,
    ne11_padded: i64,
    is_batched: bool,
    vtcm_budget: u64,
    kp: &mut MmKp,
    is_glu: bool,
    scale_size: u64,
    norm_len: u32,
    has_norm_glu: bool,
) -> bool {
    let bias_is_2d = bias.map(|b| b.ne[1] > 1).unwrap_or(false);
    let bias_batched = bias.map(|b| b.ne[2] > 1 || b.ne[3] > 1).unwrap_or(false);
    let is_tiled = (src0.flags & HTP_TENSOR_TILED) != 0;
    let aligned_tile_size = if is_tiled { htp_tile_padded_size(wtype) } else { 0 };
    let n_hvx = N_HVX as i32;
    let mdev_count = MDEV;

    let mut m_for_solver = ne11;
    let mut m_for_solver_padded = ne11_padded;
    if mdev_count > 1 && ne11 >= mdev_count as i64 {
        let m_dev0 = (ne11 as u64 + mdev_count as u64 - 1) / mdev_count as u64;
        let m_last = if ne11 as u64 > (mdev_count as u64 - 1) * m_dev0 {
            ne11 as u64 - (mdev_count as u64 - 1) * m_dev0
        } else {
            0
        };
        m_for_solver = m_dev0.max(m_last) as i64;
        m_for_solver_padded = round_up(m_for_solver.max(32) as u64, 32) as i64;
    }
    let pipeline = mm_hmx_pipeline(m_for_solver as u32);
    let is_batched_val = is_batched;
    let group_size = if ne02 > 0 { ne12 / ne02 } else { 1 };

    let mut kernel_type = if is_batched { MM_KERNEL_HMX_F16_BATCHED } else { MM_KERNEL_HMX_F16_2D };
    let min_k = hmx_w8a8_min_k(wtype);
    let needs_scale = mm_needs_scale(wtype);
    let allow_w8a8 = OPT_MM_SELECT >= 3;
    if is_tiled && mm_is_hmx_w8a8_weight_type(wtype) && allow_w8a8 && ne00_padded >= min_k as i64 && (ne00_padded % min_k as i64) == 0 {
        kernel_type = if is_batched { MM_KERNEL_HMX_W8A8_BATCHED } else { MM_KERNEL_HMX_W8A8_2D };
    }
    let has_fused_scale = scale_size > 0;
    if needs_scale && !has_fused_scale && !mm_kernel_is_hmx_w8a8(kernel_type) {
        return false;
    }
    let has_norm = norm_len != 0;
    if is_glu && !mm_kernel_is_hmx_2d(kernel_type) {
        return false;
    }
    if has_norm_glu && !mm_kernel_is_hmx_2d(kernel_type) {
        return false;
    }
    if has_norm && (ne00_padded % 64) != 0 {
        return false;
    }

    let norm_vtcm = if (norm_len as i64) < act.ne[0] { norm_len } else { ne00_padded as u32 };
    let norm_size = if has_norm { mm_fused_norm_vtcm_bytes(norm_vtcm) } else { 0 };
    let mut bias_size = bias.map(|b| round_up(ggml_nbytes(b), 128)).unwrap_or(0);
    let res_out_elem_size = type_size(dst.ty) as u64;

    let mut m_chunk = 0u64;
    let mut n_chunk = 0u64;
    let mut vtcm_size = 0u64;
    let mut use_grouped = false;
    let mut act_hvx_selected = 0i32;

    if !is_glu
        && !has_norm
        && is_batched_val
        && wtype == HTP_TYPE_F16
        && !is_tiled
        && group_size > 1
        && !bias_batched
    {
        if let Some((mc, nc, ah, vs)) = mm_hmx_solve_batched_params(
            wtype,
            ne00_padded as u32,
            ne01_padded as u32,
            m_for_solver as u32,
            group_size as u32,
            n_hvx,
            pipeline,
            bias_size,
            res_out_elem_size,
            vtcm_budget,
        ) {
            m_chunk = mc;
            n_chunk = nc;
            act_hvx_selected = ah;
            vtcm_size = vs;
            use_grouped = true;
        }
    }

    if !use_grouped {
        let res_in_elem_size = if pipeline && bias_is_2d {
            type_size(bias.unwrap().ty) as u64
        } else {
            0
        };
        if res_in_elem_size > 0 {
            bias_size = 0;
        }
        let m_id_rows = 0u32;
        let cost_m = m_for_solver as u32;
        let solve_ktype = if mm_kernel_is_hmx_w8a8(kernel_type) {
            kernel_type
        } else {
            MM_KERNEL_HMX_F16_2D
        };
        let solved = if is_glu {
            mm_hmx_solve_2d_params_core(
                solve_ktype,
                wtype,
                ne00_padded as u32,
                0,
                ne01_padded as u32,
                m_for_solver_padded as u32,
                cost_m,
                n_hvx,
                pipeline,
                false,
                aligned_tile_size,
                0,
                scale_size,
                norm_size,
                0,
                res_out_elem_size,
                true,
                vtcm_budget,
            )
        } else {
            mm_hmx_solve_2d_params_core(
                solve_ktype,
                wtype,
                ne00_padded as u32,
                m_id_rows,
                ne01_padded as u32,
                m_for_solver_padded as u32,
                cost_m,
                n_hvx,
                pipeline,
                false,
                aligned_tile_size,
                bias_size,
                scale_size,
                norm_size,
                res_in_elem_size,
                res_out_elem_size,
                false,
                vtcm_budget,
            )
        };
        match solved {
            Some((mc, nc, ah, vs)) => {
                m_chunk = mc;
                n_chunk = nc;
                act_hvx_selected = ah;
                vtcm_size = vs;
            }
            None => {
                if mm_kernel_is_hmx_w8a8(kernel_type) && !(needs_scale && !has_fused_scale) {
                    kernel_type = if is_glu { MM_KERNEL_HMX_F16_2D } else if is_batched { MM_KERNEL_HMX_F16_BATCHED } else { MM_KERNEL_HMX_F16_2D };
                    let retry = mm_hmx_solve_2d_params_core(
                        MM_KERNEL_HMX_F16_2D,
                        wtype,
                        ne00_padded as u32,
                        0,
                        ne01_padded as u32,
                        m_for_solver_padded as u32,
                        cost_m,
                        n_hvx,
                        pipeline,
                        false,
                        aligned_tile_size,
                        if is_glu { 0 } else { bias_size },
                        scale_size,
                        norm_size,
                        if is_glu { 0 } else { res_in_elem_size },
                        res_out_elem_size,
                        is_glu,
                        vtcm_budget,
                    );
                    match retry {
                        Some((mc, nc, ah, vs)) => {
                            m_chunk = mc;
                            n_chunk = nc;
                            act_hvx_selected = ah;
                            vtcm_size = vs;
                        }
                        None => return false,
                    }
                } else {
                    return false;
                }
            }
        }
    }

    let hmx_n_groups = if mm_kernel_is_hmx_w8a8(kernel_type) {
        (ne00_padded as u64 + MM_HMX_W8A8_KGROUP - 1) / MM_HMX_W8A8_KGROUP
    } else {
        1
    };
    let n_k_tiles = 1u64.max((ne00_padded / 32) as u64);

    let mut flags = 0u8;
    if pipeline {
        flags |= MM_FLAG_PIPELINE;
    }
    if mm_kernel_is_hmx_w8a8(kernel_type) && mm_use_fwht(wtype) {
        flags |= MM_FLAG_FWHT;
    }
    if use_grouped {
        flags |= MM_FLAG_GROUPED;
    }

    kp.n_hmx = 1;
    kp.hmx_n_groups = hmx_n_groups as u32;
    kp.flags = flags;
    kp.m_chunk = m_chunk as u32;
    kp.n_chunk = n_chunk as u32;
    kp.n_hvx = n_hvx as u8;
    kp.n_act_hvx = act_hvx_selected as u8;
    kp.tile_size = if is_tiled { htp_tile_size(wtype) as u32 } else { 0 };
    kp.aligned_tile_size = aligned_tile_size as u32;
    kp.vtcm_size = vtcm_size as u32;
    kp.div_n_act_hvx = init_fastdiv(act_hvx_selected as u32);
    kp.div_ne00_padded = init_fastdiv(ne00_padded as u32);
    kp.div_hmx_n_groups = init_fastdiv(hmx_n_groups as u32);
    kp.div_n_k_tiles = init_fastdiv(n_k_tiles as u32);
    kp.vtcm_bias_size = bias_size as u32;
    kp.vtcm_scale_size = scale_size as u32;
    kp.kernel_type = kernel_type;
    kp.vtcm_wtype = wtype as u8;
    true
}

fn mm_use_fwht(_wtype: u32) -> bool {
    OPT_MM_FWHT > 0
}

fn hmx_w8a8_min_k(wtype: u32) -> u32 {
    match wtype {
        16 | 10 | 11 | 12 | 13 | 14 => 256,
        41 => 128,
        _ => 64,
    }
}

fn ggml_nbytes(t: &T) -> u64 {
    (htp_row_bytes(t.ty, t.ne[0] as u32) * t.ne[1] as u64 * t.ne[2] as u64 * t.ne[3] as u64) as u64
}

// ---------------------------------------------------------------- mm：HVX 求解

#[derive(Default, Clone, Copy)]
struct HvxLayout {
    src0_bytes: u64,
    bias_bytes: u64,
    scale_bytes: u64,
    norm_bytes: u64,
    dst_bytes: u64,
    lut_bytes: u64,
    total_bytes: u64,
}

#[allow(clippy::too_many_arguments)]
fn mm_hvx_vtcm_layout_build(
    kernel_type: u8,
    wtype: u32,
    ne10: u32,
    act_nrows: u32,
    n_hvx: u32,
    dst_row_size: u64,
    src0_row_size: u64,
    act_elem_size: u64,
    bias_row_size: u64,
    scale_size: u64,
    norm_size: u64,
    gate_elem_size: u64,
    n_prefetch: u32,
    is_fused_nx: bool,
) -> HvxLayout {
    let raw_elem_size = if act_elem_size == 2 { 2u64 } else { 4u64 };
    let hvx_dst_stage_bytes = 32u64 * 128;
    let mut src0_sz = 0u64;
    let mut act_sz = 0u64;
    let mut bias_sz = if bias_row_size > 0 { mm_round_up(bias_row_size, 128) } else { 0 };
    let scale_sz = if scale_size > 0 { mm_round_up(scale_size, 128) } else { 0 };
    let norm_sz = if norm_size > 0 { mm_round_up(norm_size, 128) } else { 0 };
    let gate_row_sz = if gate_elem_size > 0 { round_up(ne10 as u64 * gate_elem_size, 128) } else { 0 };
    let gate_raw_sz = if gate_elem_size > 0 { round_up(gate_row_sz * act_nrows as u64, 128) } else { 0 };
    let mut dst_sz = 0u64;
    let mut act_raw_sz = 0u64;
    let lut_sz = if wtype == 16 { IQ2XXS_LUT_BYTES } else { 0 };

    if is_fused_nx {
        let aligned_tile_size = mm_hvx_aligned_tile_size(wtype, ne10);
        let n_k_tiles = (ne10 as u64 + htp_tile_k(wtype) as u64 - 1) / htp_tile_k(wtype) as u64;
        let tile_row_size = n_k_tiles * aligned_tile_size;
        let weight_sz_per_hvx = round_up(n_prefetch as u64 * tile_row_size, 128);
        let tiled_act_row_size = mm_tiled_act_row_size(wtype, ne10);
        let q_act_sz = round_up(tiled_act_row_size * act_nrows as u64, 128);
        let raw_row_size = mm_act_raw_row_size(ne10, raw_elem_size);
        let dst_per_hvx = if act_nrows == 1 {
            mm_round_up((dst_row_size + n_hvx as u64 - 1) / n_hvx as u64, 128).max(hvx_dst_stage_bytes)
        } else {
            hvx_dst_stage_bytes
        };
        src0_sz = weight_sz_per_hvx * n_hvx as u64;
        act_sz = q_act_sz;
        bias_sz = 0;
        dst_sz = dst_per_hvx * n_hvx as u64;
        act_raw_sz = round_up(raw_row_size * act_nrows as u64, 128);
    } else {
        let src0_row_size_padded = mm_round_up(src0_row_size, 128);
        match kernel_type {
            MM_KERNEL_HVX_F16_F16_VTCM => {
                let f16_act_row_size = mm_round_up(ne10 as u64 * 2, 128);
                act_sz = mm_round_up(f16_act_row_size * act_nrows as u64, 256);
                src0_sz = mm_round_up(n_prefetch as u64 * src0_row_size_padded, 256) * n_hvx as u64;
                dst_sz = (if act_nrows == 1 {
                    mm_round_up(dst_row_size, 128).max(hvx_dst_stage_bytes)
                } else {
                    hvx_dst_stage_bytes
                }) * n_hvx as u64;
                act_raw_sz = round_up(round_up(ne10 as u64 * raw_elem_size, 128) * act_nrows as u64, 128);
            }
            MM_KERNEL_HVX_F32_F32_VTCM | MM_KERNEL_HVX_BF16_F32_VTCM => {
                let f32_act_row_size = mm_round_up(ne10 as u64 * 4, 128);
                act_sz = mm_round_up(f32_act_row_size * act_nrows as u64, 256);
                src0_sz = mm_round_up(n_prefetch as u64 * src0_row_size_padded, 256) * n_hvx as u64;
                dst_sz = (if act_nrows == 1 {
                    mm_round_up(dst_row_size, 128).max(hvx_dst_stage_bytes)
                } else {
                    hvx_dst_stage_bytes
                }) * n_hvx as u64;
                act_raw_sz = if raw_elem_size == 2 {
                    round_up(round_up(ne10 as u64 * 2, 128) * act_nrows as u64, 128)
                } else {
                    0
                };
            }
            MM_KERNEL_HVX_QUANT_BLOCK | MM_KERNEL_HVX_QUANT_ROW => {
                let q_act_row_size = mm_tiled_act_row_size(wtype, ne10);
                let aligned_tile_size = mm_hvx_aligned_tile_size(wtype, ne10);
                let n_weight_tiles = (ne10 as u64 + htp_tile_k(wtype) as u64 - 1) / htp_tile_k(wtype) as u64;
                let tile_row_size = n_weight_tiles * aligned_tile_size;
                let tiled_vtcm_size = mm_round_up(n_prefetch as u64 * tile_row_size, 256);
                src0_sz = tiled_vtcm_size * n_hvx as u64;
                act_sz = mm_round_up(q_act_row_size * act_nrows as u64, 256);
                let dst_per_hvx = if act_nrows == 1 {
                    mm_round_up((dst_row_size + n_hvx as u64 - 1) / n_hvx as u64, 128).max(hvx_dst_stage_bytes)
                } else {
                    hvx_dst_stage_bytes
                };
                dst_sz = dst_per_hvx * n_hvx as u64;
                let raw_row_size = mm_act_raw_row_size(ne10, raw_elem_size);
                act_raw_sz = round_up(raw_row_size * act_nrows as u64, 128);
            }
            _ => {}
        }
    }

    let mut off_group_a = 0u64;
    off_group_a += act_sz;
    if bias_sz > 0 {
        off_group_a += bias_sz;
    }
    if scale_sz > 0 {
        off_group_a += scale_sz;
    }
    if norm_sz > 0 {
        off_group_a += norm_sz;
    }
    if lut_sz > 0 {
        off_group_a += lut_sz;
    }
    let mut b = 0u64;
    b += src0_sz;
    if dst_sz > 0 {
        b += dst_sz;
    }
    let group_b_size = b;
    let mut c = 0u64;
    if act_raw_sz > 0 {
        c += act_raw_sz;
    }
    if gate_raw_sz > 0 {
        c += gate_raw_sz;
    }
    HvxLayout {
        src0_bytes: src0_sz,
        bias_bytes: bias_sz,
        scale_bytes: scale_sz,
        norm_bytes: norm_sz,
        dst_bytes: dst_sz,
        lut_bytes: lut_sz,
        total_bytes: off_group_a + group_b_size.max(c),
    }
}

/// htp_mm_hvx_solve_vtcm_params_ex → (layout, m_chunk)
#[allow(clippy::too_many_arguments)]
fn mm_hvx_solve_vtcm_params(
    kernel_type: u8,
    wtype: u32,
    ne10: u32,
    act_nrows: u32,
    n_hvx: u32,
    dst_row_size: u64,
    src0_row_size: u64,
    act_elem_size: u64,
    bias_row_size: u64,
    scale_size: u64,
    norm_size: u64,
    gate_elem_size: u64,
    n_prefetch: u32,
    vtcm_budget: u64,
) -> Option<(HvxLayout, u32)> {
    let raw_elem_size = if act_elem_size == 2 { 2u64 } else { 4u64 };
    let build = |m: u32| {
        mm_hvx_vtcm_layout_build(
            kernel_type,
            wtype,
            ne10,
            m,
            n_hvx,
            dst_row_size,
            src0_row_size,
            raw_elem_size,
            bias_row_size,
            scale_size,
            norm_size,
            gate_elem_size,
            n_prefetch,
            false,
        )
    };
    let l = build(act_nrows);
    if l.total_bytes <= vtcm_budget {
        return Some((l, act_nrows));
    }
    let fixed_bytes = l.src0_bytes + l.bias_bytes + l.scale_bytes + l.norm_bytes + l.dst_bytes + l.lut_bytes;
    if vtcm_budget <= fixed_bytes {
        return None;
    }
    let avail_act = vtcm_budget - fixed_bytes;
    let row_size = if kernel_type == MM_KERNEL_HVX_QUANT_ROW || kernel_type == MM_KERNEL_HVX_QUANT_BLOCK {
        mm_tiled_act_row_size(wtype, ne10)
    } else if kernel_type == MM_KERNEL_HVX_F16_F16_VTCM {
        round_up(ne10 as u64 * 2, 128)
    } else {
        round_up(ne10 as u64 * 4, 128)
    };
    if row_size == 0 {
        return None;
    }
    let mut eff_row_size = row_size;
    if kernel_type == MM_KERNEL_HVX_QUANT_ROW || kernel_type == MM_KERNEL_HVX_QUANT_BLOCK {
        eff_row_size += mm_act_raw_row_size(ne10, raw_elem_size);
    }
    if gate_elem_size > 0 {
        eff_row_size += round_up(ne10 as u64 * gate_elem_size, 128);
    }
    let mut m_chunk = (avail_act / eff_row_size) as u32;
    if m_chunk > 1 {
        m_chunk &= !1u32;
    }
    if m_chunk > act_nrows {
        m_chunk = act_nrows;
    }
    if m_chunk < 1 {
        return None;
    }
    let mut l = build(m_chunk);
    while m_chunk > 2 && l.total_bytes > vtcm_budget {
        m_chunk -= 2;
        l = build(m_chunk);
    }
    if m_chunk > 1 && l.total_bytes > vtcm_budget {
        m_chunk = 1;
        l = build(m_chunk);
    }
    if l.total_bytes <= vtcm_budget {
        Some((l, m_chunk))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn mm_solve_hvx(
    src0: &T,
    src1: &T,
    dst: &T,
    wtype: u32,
    is_tiled: bool,
    ne10: i64,
    ne11: i64,
    ne12: i64,
    ne13: i64,
    bias_row_size: u64,
    vtcm_budget: u64,
    kp: &mut MmKp,
    scale_size: u64,
    norm_len: u32,
    gate_elem_size: u64,
) {
    if OPT_MM_SELECT < 1 {
        kp.kernel_type = MM_KERNEL_UNSUPPORTED;
        return;
    }
    if norm_len != 0 && (ne10 % 64) != 0 {
        kp.kernel_type = MM_KERNEL_UNSUPPORTED;
        return;
    }
    let norm_size = if norm_len != 0 { mm_fused_norm_vtcm_bytes(norm_len) } else { 0 };
    let n_hvx = N_HVX;
    kp.n_hmx = 0;
    kp.n_hvx = n_hvx as u8;
    kp.vtcm_wtype = wtype as u8;

    let src1_nrows = (ne11 * ne12 * ne13) as u32;
    let act_elem_size = type_size(src1.ty) as u64;
    let dst_row_size = dst.ne[0] as u64 * 4;

    if is_tiled {
        kp.tile_size = htp_tile_size(wtype) as u32;
        kp.aligned_tile_size = mm_hvx_aligned_tile_size(wtype, ne10 as u32) as u32;
        let k_align = (ne10 % htp_tile_k(wtype) as i64) == 0;
        if k_align && OPT_MM_SELECT >= 1 {
            kp.act_row_size = mm_tiled_act_row_size(wtype, ne10 as u32) as u32;
            kp.kernel_type = if (src1_nrows as i64) < n_hvx as i64 {
                MM_KERNEL_HVX_QUANT_BLOCK
            } else {
                MM_KERNEL_HVX_QUANT_ROW
            };
            let max_prefetch = if (src1_nrows as i64) > MM_HMX_MIN_NROWS as i64 { 2u32 } else { 16 };
            let mut best_n_prefetch = 2u32;
            let mut d = max_prefetch;
            while d >= 2 {
                let l = mm_hvx_vtcm_layout_build(
                    kp.kernel_type,
                    wtype,
                    ne10 as u32,
                    src1_nrows,
                    n_hvx,
                    dst_row_size,
                    src0.nb[1] as u64,
                    act_elem_size,
                    bias_row_size,
                    scale_size,
                    norm_size,
                    gate_elem_size,
                    d,
                    false,
                );
                if l.total_bytes <= vtcm_budget {
                    best_n_prefetch = d;
                    break;
                }
                d /= 2;
            }
            if let Some((l, m_chunk)) = mm_hvx_solve_vtcm_params(
                kp.kernel_type,
                wtype,
                ne10 as u32,
                src1_nrows,
                n_hvx,
                dst_row_size,
                src0.nb[1] as u64,
                act_elem_size,
                bias_row_size,
                scale_size,
                norm_size,
                gate_elem_size,
                best_n_prefetch,
                vtcm_budget,
            ) {
                kp.n_prefetch = best_n_prefetch as u8;
                kp.m_chunk = if m_chunk < src1_nrows { m_chunk } else { 0 };
                kp.vtcm_size = l.total_bytes as u32;
                kp.vtcm_bias_size = l.bias_bytes as u32;
                kp.vtcm_scale_size = l.scale_bytes as u32;
                return;
            }
        }
        kp.kernel_type = MM_KERNEL_UNSUPPORTED;
        return;
    } else if wtype == HTP_TYPE_F16 || wtype == HTP_TYPE_F32 || wtype == HTP_TYPE_BF16 {
        let (ktype, act_elem) = if wtype == HTP_TYPE_F32 {
            (MM_KERNEL_HVX_F32_F32_VTCM, 4u64)
        } else if wtype == HTP_TYPE_BF16 {
            (MM_KERNEL_HVX_BF16_F32_VTCM, 4u64)
        } else {
            (MM_KERNEL_HVX_F16_F16_VTCM, 2u64)
        };
        if let Some((l, m_chunk)) = mm_hvx_solve_vtcm_params(
            ktype,
            wtype,
            ne10 as u32,
            src1_nrows,
            n_hvx,
            dst_row_size,
            src0.nb[1] as u64,
            act_elem_size,
            bias_row_size,
            0,
            norm_size,
            gate_elem_size,
            16,
            vtcm_budget,
        ) {
            kp.kernel_type = ktype;
            kp.m_chunk = if m_chunk < src1_nrows { m_chunk } else { 0 };
            kp.act_row_size = round_up(ne10 as u64 * act_elem, 128) as u32;
            kp.vtcm_size = l.total_bytes as u32;
            kp.vtcm_bias_size = l.bias_bytes as u32;
            kp.n_prefetch = 16;
            return;
        }
    }
    kp.kernel_type = MM_KERNEL_UNSUPPORTED;
}

fn mm_smallk_solve(
    k: u32,
    q: u32,
    n: u32,
    n_batch: u32,
    n_hvx: u32,
    vtcm_budget: u64,
) -> Option<(u32, u64)> {
    let n_round = ((n + 63) / 64) * 64;
    let cb_cap = n_round.min(MM_SMALLK_MAX_CB);
    let total_of = |cb: u32| -> u64 {
        let x_bytes = align_up(cb as u64 * k as u64 * 4, 128);
        let s_bytes = 128u64;
        let bc_bytes = q as u64 * k as u64 * 128;
        let xh_bytes = k as u64 * cb as u64 * 2;
        let soa_bytes = k as u64 * cb as u64 * 4;
        let acc_bytes = q as u64 * cb as u64 * 4;
        let h16_bytes = q as u64 * cb as u64 * 2;
        let out_bytes = q as u64 * cb as u64 * 4;
        let nh = n_hvx as u64;
        nh * 2 * x_bytes + nh * 2 * s_bytes + nh * bc_bytes + nh * xh_bytes + nh * soa_bytes + nh * acc_bytes + nh * h16_bytes + nh * 2 * out_bytes
    };
    let mut best = 0u32;
    let mut cb = cb_cap;
    while cb >= 64 {
        let total = total_of(cb);
        if total <= vtcm_budget {
            best = cb;
            let ncb = (n + cb - 1) / cb;
            if n_batch as u64 * ncb as u64 >= 2 * n_hvx as u64 {
                break;
            }
        }
        cb -= 64;
    }
    if best == 0 {
        None
    } else {
        Some((best, total_of(best)))
    }
}

fn mm_solve_smallk(src0: &T, src1: &T, dst: &T, kp: &mut MmKp) -> bool {
    if OPT_MM_SELECT < 1 {
        return false;
    }
    let f32f16 = |t: u32| t == HTP_TYPE_F32 || t == HTP_TYPE_F16;
    if !f32f16(src0.ty) || !f32f16(src1.ty) || !f32f16(dst.ty) {
        return false;
    }
    if src0.ne[0] < 1 || src0.ne[0] > MM_SMALLK_MAX_K || src1.ne[0] != src0.ne[0] {
        return false;
    }
    let k = src0.ne[0] as u32;
    let es = type_size(dst.ty);
    let es0 = type_size(src0.ty);
    let es1 = type_size(src1.ty);
    if src0.nb[0] != es0
        || src1.nb[0] != es1
        || dst.nb[0] != es
        || src0.nb[1] != k as i64 * es0
        || src1.nb[1] != k as i64 * es1
    {
        return false;
    }
    if src0.ne[1] < 1 || src0.ne[1] > u32::MAX as i64 || src1.ne[1] < 1 || src1.ne[1] > u32::MAX as i64 {
        return false;
    }
    let ne01 = src0.ne[1];
    let ne11 = src1.ne[1];
    let (swap, q, n) = if ne01 <= MM_SMALLK_MAX_Q && ne11 >= MM_SMALLK_MIN_N {
        if dst.nb[1] != ne01 * es {
            return false;
        }
        (false, ne01 as u32, ne11 as u32)
    } else if ne11 <= MM_SMALLK_MAX_Q && ne01 >= MM_SMALLK_MIN_N {
        (true, ne11 as u32, ne01 as u32)
    } else {
        return false;
    };
    let n_hvx = N_HVX;
    let n_batch = (src1.ne[2] * src1.ne[3]) as u32;
    let Some((cb, total)) = mm_smallk_solve(k, q, n, n_batch, n_hvx, vtcm_usable()) else {
        return false;
    };
    kp.kernel_type = MM_KERNEL_HVX_SMALLK;
    kp.n_hvx = n_hvx as u8;
    kp.m_chunk = cb;
    kp.vtcm_size = total as u32;
    kp.flags = if swap { MM_FLAG_SWAP } else { 0 };
    kp.n_chunk = (n + cb - 1) / cb;
    true
}

/// htp_kparams_solve_matmul_impl
#[allow(clippy::too_many_arguments)]
fn mm_solve_matmul_impl(
    src0: &T,
    src1: &T,
    bias: Option<&T>,
    dst: &T,
    kp: &mut MmKp,
    norm_len: u32,
    gate_elem_size: u64,
) -> bool {
    let ne00 = src0.ne[0];
    let ne02 = src0.ne[2];
    let ne03 = src0.ne[3];
    let ne10 = src1.ne[0];
    let ne11 = src1.ne[1];
    let ne12 = src1.ne[2];
    let ne13 = src1.ne[3];

    let is_tiled = (src0.flags & HTP_TENSOR_TILED) != 0;
    let wtype = if is_tiled && (src0.ty == HTP_TYPE_F32 || src0.ty == HTP_TYPE_BF16) {
        HTP_TYPE_F16
    } else {
        src0.ty
    };
    let is_batched = ne02 * ne03 > 1 || ne12 * ne13 > 1;
    let flat_k_pad = mm_flat_k_pad(src0, is_batched);
    let ne01 = src0.ne[1];
    let ne00_padded = if is_tiled {
        round_up(ne00 as u64, htp_tile_k(wtype) as u64) as i64
    } else if flat_k_pad {
        round_up(ne00 as u64, 32) as i64
    } else {
        ne00
    };
    let ne11_padded = round_up(ne11 as u64, 32) as i64;
    let ne01_tiled = round_up(ne01 as u64, 32) as i64;
    let vtcm_budget = vtcm_usable();
    let hmx_scale_size = 0u64;
    let hvx_scale_size = 0u64;
    let hmx_enabled = N_HMX > 0 && OPT_MM_SELECT >= 2;
    let has_norm = norm_len != 0;

    let mut done = false;
    if bias.is_none()
        && !is_tiled
        && !has_norm
        && mm_solve_smallk(src0, src1, dst, kp)
    {
        done = true;
    }
    if !done && hmx_enabled && mm_is_hmx_eligible(src0, src1, is_batched, flat_k_pad) {
        if mm_solve_hmx(
            src0,
            src1,
            bias,
            dst,
            wtype,
            ne00_padded,
            ne01_tiled,
            ne02,
            ne11,
            ne12,
            ne11_padded,
            is_batched,
            vtcm_budget,
            kp,
            false,
            hmx_scale_size,
            norm_len,
            gate_elem_size != 0,
        ) {
            if flat_k_pad {
                kp.flags |= MM_FLAG_PAD_K;
            }
            done = true;
        }
    }
    if !done {
        mm_solve_hvx(
            src0,
            src1,
            dst,
            wtype,
            is_tiled,
            ne10,
            ne11,
            ne12,
            ne13,
            bias.map(|b| b.nb[1] as u64).unwrap_or(0),
            vtcm_budget,
            kp,
            hvx_scale_size,
            norm_len,
            gate_elem_size,
        );
    }

    kp.div_ne12_ne1 = init_fastdiv((ne12 * ne11) as u32);
    kp.div_ne1 = init_fastdiv(ne11 as u32);
    kp.div_r2 = init_fastdiv(if ne02 > 0 && ne12 >= ne02 { (ne12 / ne02) as u32 } else { 1 });
    kp.div_r3 = init_fastdiv(if ne03 > 0 && ne13 >= ne03 { (ne13 / ne03) as u32 } else { 1 });
    kp.div_ne12 = init_fastdiv(ne12 as u32);

    if kp.kernel_type == MM_KERNEL_UNSUPPORTED || kp.vtcm_size as u64 > vtcm_budget {
        return false;
    }
    true
}

/// htp_kparams_solve_mmnx
#[allow(clippy::too_many_arguments)]
fn mm_solve_mmnx(
    src0: &T,
    act: &T,
    dst: &T,
    n_weights: i32,
    kp: &mut MmKp,
    hmx_scale_size: u64,
    hvx_scale_size: u64,
    norm_len: u32,
    gate_elem_size: u64,
) -> bool {
    let n_hvx = N_HVX;
    let vtcm_budget = vtcm_usable();
    kp.n_hvx = n_hvx as u8;

    let ne00 = src0.ne[0];
    let ne01 = src0.ne[1];
    let ne02 = src0.ne[2];
    let ne03 = src0.ne[3];
    let ne10 = act.ne[0];
    let ne11 = act.ne[1];
    let ne12 = act.ne[2];
    let ne13 = act.ne[3];
    let is_tiled = (src0.flags & HTP_TENSOR_TILED) != 0;
    let wtype = if is_tiled && (src0.ty == HTP_TYPE_F32 || src0.ty == HTP_TYPE_BF16) {
        HTP_TYPE_F16
    } else {
        src0.ty
    };
    let ne00_padded = if is_tiled { round_up(ne00 as u64, htp_tile_k(wtype) as u64) as i64 } else { ne00 };
    let ne11_padded = round_up(ne11 as u64, 32) as i64;
    let ne01_tiled = round_up(ne01 as u64, 32) as i64;
    let is_batched = ne02 * ne03 > 1 || ne12 * ne13 > 1;

    let hmx_enabled = N_HMX > 0 && OPT_MM_SELECT >= 2;
    if hmx_enabled && mm_is_hmx_eligible(src0, act, is_batched, false) {
        if mm_solve_hmx(
            src0,
            act,
            None,
            dst,
            wtype,
            ne00_padded,
            ne01_tiled,
            ne02,
            ne11,
            ne12,
            ne11_padded,
            is_batched,
            vtcm_budget,
            kp,
            false,
            hmx_scale_size,
            norm_len,
            gate_elem_size != 0,
        ) {
            kp.n_weights = n_weights as u8;
            kp.div_ne12_ne1 = init_fastdiv((ne12 * ne11) as u32);
            kp.div_ne1 = init_fastdiv(ne11 as u32);
            kp.div_r2 = init_fastdiv(if ne02 > 0 && ne12 >= ne02 { (ne12 / ne02) as u32 } else { 1 });
            kp.div_r3 = init_fastdiv(if ne03 > 0 && ne13 >= ne03 { (ne13 / ne03) as u32 } else { 1 });
            kp.div_ne12 = init_fastdiv(ne12 as u32);
            return kp.vtcm_size as u64 <= vtcm_budget;
        }
    }

    if !is_tiled
        || (act.ty != HTP_TYPE_F32 && act.ty != HTP_TYPE_F16)
        || ne10 % 32 != 0
        || (norm_len != 0 && (ne10 % 64) != 0)
    {
        kp.kernel_type = MM_KERNEL_UNSUPPORTED;
        return false;
    }
    let act_nrows = (ne11 * ne12 * ne13) as u32;
    let hvx_ktype = if (act_nrows as i64) < n_hvx as i64 {
        MM_KERNEL_HVX_QUANT_BLOCK
    } else {
        MM_KERNEL_HVX_QUANT_ROW
    };
    let act_row_size = mm_tiled_act_row_size(wtype, ne10 as u32);
    let act_elem_size = type_size(act.ty) as u64;
    let src0_row_size = src0.nb[1] as u64;
    let dst_row_size = src0.ne[1] as u64 * 4;
    let norm_size = if norm_len != 0 { mm_fused_norm_vtcm_bytes(norm_len) } else { 0 };
    let max_prefetch = if act_nrows > MM_HMX_MIN_NROWS { 2u32 } else { 16 };
    let mut best_n_prefetch = 2u32;
    let mut d = max_prefetch;
    while d >= 2 {
        let l = mm_hvx_vtcm_layout_build(
            hvx_ktype,
            wtype,
            ne10 as u32,
            act_nrows,
            n_hvx,
            dst_row_size,
            src0_row_size,
            act_elem_size,
            0,
            hvx_scale_size,
            norm_size,
            gate_elem_size,
            d,
            true,
        );
        if l.total_bytes <= vtcm_budget {
            best_n_prefetch = d;
            break;
        }
        d /= 2;
    }
    let l = mm_hvx_vtcm_layout_build(
        hvx_ktype,
        wtype,
        ne10 as u32,
        act_nrows,
        n_hvx,
        dst_row_size,
        src0_row_size,
        act_elem_size,
        0,
        hvx_scale_size,
        norm_size,
        gate_elem_size,
        best_n_prefetch,
        true,
    );
    if OPT_MM_SELECT >= 1 && l.total_bytes <= vtcm_budget {
        kp.kernel_type = hvx_ktype;
        kp.tile_size = htp_tile_size(wtype) as u32;
        kp.aligned_tile_size = mm_hvx_aligned_tile_size(wtype, ne10 as u32) as u32;
        kp.act_row_size = act_row_size as u32;
        kp.vtcm_bias_size = 0;
        kp.vtcm_scale_size = l.scale_bytes as u32;
        kp.vtcm_size = l.total_bytes as u32;
        kp.n_prefetch = best_n_prefetch as u8;
        kp.n_weights = n_weights as u8;
        kp.vtcm_wtype = wtype as u8;
    } else {
        kp.kernel_type = MM_KERNEL_UNSUPPORTED;
        return false;
    }
    kp.div_ne12_ne1 = init_fastdiv((ne12 * ne11) as u32);
    kp.div_ne1 = init_fastdiv(ne11 as u32);
    kp.div_r2 = init_fastdiv(if ne02 > 0 && ne12 >= ne02 { (ne12 / ne02) as u32 } else { 1 });
    kp.div_r3 = init_fastdiv(if ne03 > 0 && ne13 >= ne03 { (ne13 / ne03) as u32 } else { 1 });
    kp.div_ne12 = init_fastdiv(ne12 as u32);
    kp.vtcm_size as u64 <= vtcm_budget
}

/// htp_kparams_solve_mmnx_glu
#[allow(clippy::too_many_arguments)]
fn mm_solve_mmnx_glu(
    w_gate: &T,
    w_up: &T,
    act: &T,
    dst: &T,
    glu_op: u8,
    kp: &mut MmKp,
    scale_size: u64,
    norm_len: u32,
    has_norm_glu: bool,
) -> bool {
    if N_HMX == 0 || OPT_MM_SELECT < 2 {
        return false;
    }
    if w_gate.ty != w_up.ty
        || w_gate.ne[0] != w_up.ne[0]
        || w_gate.ne[1] != w_up.ne[1]
        || !w_gate.is_matrix()
        || !w_up.is_matrix()
        || !w_up.is_contiguous()
        || w_gate.nb[1] != w_up.nb[1]
        || ((w_gate.flags & HTP_TENSOR_TILED) != 0) != ((w_up.flags & HTP_TENSOR_TILED) != 0)
    {
        return false;
    }
    if !mm_check_types(w_gate, act, dst) || !mm_check_types(w_up, act, dst) {
        return false;
    }
    let vtcm_budget = vtcm_usable();
    kp.n_hvx = N_HVX as u8;

    let ne00 = w_gate.ne[0];
    let ne01 = w_gate.ne[1];
    let ne02 = w_gate.ne[2];
    let ne03 = w_gate.ne[3];
    let ne11 = act.ne[1];
    let ne12 = act.ne[2];
    let ne13 = act.ne[3];
    let is_tiled = (w_gate.flags & HTP_TENSOR_TILED) != 0;
    let wtype = if is_tiled && (w_gate.ty == HTP_TYPE_F32 || w_gate.ty == HTP_TYPE_BF16) {
        HTP_TYPE_F16
    } else {
        w_gate.ty
    };
    let tile_k = htp_tile_k(wtype) as i64;
    let ne00_padded = if is_tiled { round_up(ne00 as u64, tile_k as u64) as i64 } else { ne00 };
    let ne11_padded = round_up(ne11 as u64, 32) as i64;
    let ne01_tiled = round_up(ne01 as u64, 32) as i64;
    let is_batched = ne02 * ne03 > 1 || ne12 * ne13 > 1;
    let k_ok = if is_tiled {
        tile_k > 0 && (ne00 % tile_k) == 0
    } else {
        (ne00 & 31) == 0
    };
    if is_batched || !k_ok || !mm_is_hmx_eligible(w_gate, act, false, false) {
        return false;
    }
    if !mm_solve_hmx(
        w_gate,
        act,
        None,
        dst,
        wtype,
        ne00_padded,
        ne01_tiled,
        ne02,
        ne11,
        ne12,
        ne11_padded,
        false,
        vtcm_budget,
        kp,
        true,
        scale_size,
        norm_len,
        has_norm_glu,
    ) {
        return false;
    }
    kp.n_weights = 2;
    kp.glu_op = glu_op;
    kp.div_ne12_ne1 = init_fastdiv((ne12 * ne11) as u32);
    kp.div_ne1 = init_fastdiv(ne11 as u32);
    kp.div_r2 = init_fastdiv(if ne02 > 0 && ne12 >= ne02 { (ne12 / ne02) as u32 } else { 1 });
    kp.div_r3 = init_fastdiv(if ne03 > 0 && ne13 >= ne03 { (ne13 / ne03) as u32 } else { 1 });
    kp.div_ne12 = init_fastdiv(ne12 as u32);
    kp.n_hmx == 1 && mm_kernel_is_hmx_2d(kp.kernel_type) && kp.vtcm_size as u64 <= vtcm_budget
}

// ---------------------------------------------------------------- mm 入口（solve_mm_node 的对应）

#[derive(Clone, Copy, Default)]
pub struct Preseed {
    pub norm_w_idx: u8,
    pub norm_glu_op: u8,
    pub norm_eps: f32,
    pub glu_op: u8,
}

fn solve_mm_node(op: &Op, pre: Preseed) -> Option<[i32; HTP_OP_MAX_KERN_PARAMS]> {
    let src0 = op.src.first().copied()?;
    let src1 = op.src.get(1).copied()?;
    let dst = op.dst;

    if op.opcode == HTP_OP_MUL_MAT {
        if !mm_check_types(src0, src1, dst) {
            return None;
        }
        let mut kp: MmKp = zeroed();
        kp.norm_w_idx = pre.norm_w_idx;
        kp.norm_glu_op = pre.norm_glu_op;
        kp.norm_eps = pre.norm_eps;
        kp.glu_op = pre.glu_op;
        let norm_len = if pre.norm_w_idx != 0 {
            op.src[pre.norm_w_idx as usize].ne[0] as u32
        } else {
            0
        };
        let gate_elem_size = if pre.norm_glu_op != 0 {
            type_size(op.src[pre.norm_w_idx as usize + 1].ty) as u64
        } else {
            0
        };
        if !mm_solve_matmul_impl(src0, src1, None, dst, &mut kp, norm_len, gate_elem_size) {
            return None;
        }
        kp.norm_w_idx = pre.norm_w_idx;
        kp.norm_glu_op = pre.norm_glu_op;
        kp.norm_eps = pre.norm_eps;
        kp.glu_op = pre.glu_op;
        return Some(pack(&kp));
    }

    if op.opcode == HTP_OP_MUL_MAT_ADD {
        let mut kp: MmKp = zeroed();
        kp.norm_w_idx = pre.norm_w_idx;
        kp.norm_glu_op = pre.norm_glu_op;
        kp.norm_eps = pre.norm_eps;
        kp.glu_op = pre.glu_op;
        let has_norm = pre.norm_w_idx != 0;
        let has_norm_glu = pre.norm_glu_op != 0;
        let norm_extra = if has_norm { if has_norm_glu { 2 } else { 1 } } else { 0 };
        let n_in = op.src.len();
        if n_in != 3 + norm_extra && n_in != 4 + norm_extra {
            return None;
        }
        let norm_len = if has_norm {
            op.src[pre.norm_w_idx as usize].ne[0] as u32
        } else {
            0
        };
        let gate_elem_size = if has_norm_glu {
            type_size(op.src[pre.norm_w_idx as usize + 1].ty) as u64
        } else {
            0
        };
        let bias = op.src[2];
        if (bias.ty != HTP_TYPE_F32 && bias.ty != HTP_TYPE_F16)
            || bias.nb[0] != type_size(bias.ty)
            || !mm_check_types(src0, src1, dst)
        {
            return None;
        }
        if !mm_solve_matmul_impl(src0, src1, Some(bias), dst, &mut kp, norm_len, gate_elem_size) {
            return None;
        }
        return Some(pack(&kp));
    }

    if op.opcode == HTP_OP_MUL_MAT_NX {
        let n_w = op.outputs.len();
        if n_w == 0 {
            return None;
        }
        let mut kp: MmKp = zeroed();
        kp.norm_w_idx = pre.norm_w_idx;
        kp.norm_glu_op = pre.norm_glu_op;
        kp.norm_eps = pre.norm_eps;
        let has_norm = pre.norm_w_idx != 0;
        let has_norm_glu = pre.norm_glu_op != 0;
        let base_extra = 1 + if has_norm { if has_norm_glu { 2 } else { 1 } } else { 0 };
        if op.src.len() != n_w + base_extra && op.src.len() != 2 * n_w + base_extra {
            return None;
        }
        let norm_len = if has_norm {
            op.src[pre.norm_w_idx as usize].ne[0] as u32
        } else {
            0
        };
        let gate_elem_size = if has_norm_glu {
            type_size(op.src[pre.norm_w_idx as usize + 1].ty) as u64
        } else {
            0
        };
        let act = op.src[n_w];
        // 归一：取最宽权重、最大 dst 类型（本项目所有 NX 图都同类型，保持与 C++ 同判据）
        let mut w_for_solve = op.src[0];
        let mut max_dst_ty = op.outputs[0].ty;
        let mut max_raw_wtype = w_for_solve.ty;
        let mut max_raw_bytes = mm_tiled_raw_bytes_per_col_tile(w_for_solve.ty, act.ne[0] as u32);
        let mut max_hvx_raw = mm_hvx_tiled_raw_bytes_per_col_tile(w_for_solve.ty, act.ne[0] as u32);
        let mut max_nb1 = w_for_solve.nb[1];
        for i in 0..n_w {
            let wi = op.src[i];
            if !mm_check_types(wi, act, op.outputs[i]) {
                return None;
            }
            if wi.ne[1] > w_for_solve.ne[1] {
                w_for_solve = wi;
            }
            let raw = mm_tiled_raw_bytes_per_col_tile(wi.ty, act.ne[0] as u32);
            let hvx_raw = mm_hvx_tiled_raw_bytes_per_col_tile(wi.ty, act.ne[0] as u32);
            if raw > max_raw_bytes || (raw == max_raw_bytes && hvx_raw > max_hvx_raw) {
                max_raw_bytes = raw;
                max_hvx_raw = hvx_raw;
                max_raw_wtype = wi.ty;
            }
            if wi.nb[1] > max_nb1 {
                max_nb1 = wi.nb[1];
            }
            if type_size(op.outputs[i].ty) > type_size(max_dst_ty) {
                max_dst_ty = op.outputs[i].ty;
            }
        }
        let mut w_solve = *w_for_solve;
        w_solve.ty = max_raw_wtype;
        w_solve.nb[0] = type_size(max_raw_wtype);
        w_solve.nb[1] = row_size(max_raw_wtype, w_solve.ne[0]);
        w_solve.nb[2] = w_solve.nb[1] * w_solve.ne[1];
        w_solve.nb[3] = w_solve.nb[2] * w_solve.ne[2];
        let mut d_solve = *op.outputs[0];
        d_solve.ty = max_dst_ty;
        if !mm_solve_mmnx(
            &w_solve,
            act,
            &d_solve,
            n_w as i32,
            &mut kp,
            0,
            0,
            norm_len,
            gate_elem_size,
        ) {
            return None;
        }
        kp.norm_w_idx = pre.norm_w_idx;
        kp.norm_glu_op = pre.norm_glu_op;
        kp.norm_eps = pre.norm_eps;
        let ok = if kp.n_hmx != 0 {
            mm_kernel_is_hmx_2d(kp.kernel_type)
        } else {
            let is_tiled = (op.src[0].flags & HTP_TENSOR_TILED) != 0;
            is_tiled && (kp.kernel_type == MM_KERNEL_HVX_QUANT_ROW || kp.kernel_type == MM_KERNEL_HVX_QUANT_BLOCK)
        };
        if !ok {
            return None;
        }
        return Some(pack(&kp));
    }

    if op.opcode == HTP_OP_MUL_MAT_NX_GLU {
        let mut kp: MmKp = zeroed();
        kp.norm_w_idx = pre.norm_w_idx;
        kp.norm_glu_op = pre.norm_glu_op;
        kp.norm_eps = pre.norm_eps;
        kp.glu_op = pre.glu_op;
        let has_norm = pre.norm_w_idx != 0;
        let has_norm_glu = pre.norm_glu_op != 0;
        let norm_extra = if has_norm { if has_norm_glu { 2 } else { 1 } } else { 0 };
        let n_in = op.src.len();
        if (n_in != 3 + norm_extra && n_in != 5 + norm_extra) || op.outputs.len() != 1 {
            return None;
        }
        let norm_len = if has_norm {
            op.src[pre.norm_w_idx as usize].ne[0] as u32
        } else {
            0
        };
        if !mm_solve_mmnx_glu(
            op.src[0],
            op.src[1],
            op.src[2],
            &op.outputs[0],
            pre.glu_op,
            &mut kp,
            0,
            norm_len,
            has_norm_glu,
        ) {
            return None;
        }
        kp.norm_w_idx = pre.norm_w_idx;
        kp.norm_glu_op = pre.norm_glu_op;
        kp.norm_eps = pre.norm_eps;
        return Some(pack(&kp));
    }

    None
}

// ---------------------------------------------------------------- 入口






pub fn solve(op: &Op, pre: Preseed) -> Option<[i32; HTP_OP_MAX_KERN_PARAMS]> {
    if matches!(
        op.opcode,
        HTP_OP_MUL_MAT | HTP_OP_MUL_MAT_ADD | HTP_OP_MUL_MAT_NX | HTP_OP_MUL_MAT_NX_GLU
    ) {
        return solve_mm_node(op, pre);
    }
    if is_unary_op(op.opcode) {
        return solve_unary(op);
    }
    if is_glu_op(op.opcode) {
        return solve_glu(op);
    }
    match op.opcode {
        HTP_OP_GET_ROWS => solve_get_rows(op),
        HTP_OP_SET_ROWS | HTP_OP_SET_ROWS_FWHT => solve_set_rows(op),
        HTP_OP_ROPE | HTP_OP_ROPE_FWHT => solve_rope(op),
        HTP_OP_REPEAT => solve_repeat(op),
        HTP_OP_IM2COL => solve_im2col(op),
        HTP_OP_CPY => solve_cpy(op),
        HTP_OP_ADD | HTP_OP_MUL | HTP_OP_SUB | HTP_OP_DIV => solve_binary_impl(op),
        HTP_OP_FLASH_ATTN_EXT => solve_flash_attn(op),
        _ => None,
    }
}
