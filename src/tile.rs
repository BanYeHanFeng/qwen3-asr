//! 权重 tiled 重排（照 htp-repack.cpp：32x32 tile 网格）。
//! Q8_0 1088 B/tile；Q4_0 / IQ4_NL / IQ4_XS 共用 576 B 的 4 bit tile（512 B 平面 + 32×f16 scale）；
//! float 2048 B/tile。IQ4_XS 的 256 元素超块在 tile 里退化成 8 个 IQ4_NL 组（scale 折成 f16）。

use crate::gguf::*;
use crate::htp::*;

pub const TILE_SIZE_Q8_0: usize = 1088;
pub const TILE_SIZE_4BIT: usize = 576;
pub const TILE_SIZE_Q5_K: usize = 768;
pub const TILE_SIZE_F16: usize = 2048;

fn round_up(x: u64, m: u64) -> u64 {
    x.div_ceil(m) * m
}

pub fn is_quantized(ty: u32) -> bool {
    matches!(
        ty,
        GGML_TYPE_Q4_0 | GGML_TYPE_Q5_0 | GGML_TYPE_Q8_0 | GGML_TYPE_Q5_K | GGML_TYPE_IQ4_NL | GGML_TYPE_IQ4_XS
    )
}

pub fn is_tiled_weight_type(ty: u32) -> bool {
    matches!(
        ty,
        GGML_TYPE_Q4_0
            | GGML_TYPE_Q5_0
            | GGML_TYPE_Q8_0
            | GGML_TYPE_Q5_K
            | GGML_TYPE_IQ4_NL
            | GGML_TYPE_IQ4_XS
            | GGML_TYPE_F16
            | GGML_TYPE_F32
            | GGML_TYPE_BF16
    )
}

/// htp_is_tiled_weight_tensor：量化权重恒可 tile；float 要求 ne1 > 1；都要求 ne0 % 32 == 0。
pub fn is_tiled_weight_tensor(ty: u32, ne: [u64; 4]) -> bool {
    if !is_tiled_weight_type(ty) {
        return false;
    }
    if ne[0] < 32 || ne[0] % 32 != 0 || ne[3] != 1 {
        return false;
    }
    if !is_quantized(ty) {
        return ne[1] > 1;
    }
    true
}

pub fn tiled_row_size(ty: u32, ne0: u64) -> u64 {
    match ty {
        GGML_TYPE_F16 | GGML_TYPE_F32 | GGML_TYPE_BF16 => ne0 * 2,
        // IQ4_XS 落盘 4.25 bpw，tile 里按 IQ4_NL 存（4.5 bpw）；Q5_K 768 B/tile
        GGML_TYPE_IQ4_XS => (ne0 / 32) * 18,
        GGML_TYPE_Q5_K => (ne0 / 32) * (TILE_SIZE_Q5_K as u64 / 32),
        _ => row_size(ty, ne0),
    }
}

pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 | ((mant >> 13) as u16) } else { 0 };
    }
    let he = exp - 127 + 15;
    if he >= 31 {
        return sign | 0x7c00;
    }
    if he <= 0 {
        if he < -10 {
            return sign;
        }
        // 次正规数：隐含前导 1 后移 (1 - he) 位，RNE
        let m = mant | 0x80_0000;
        let shift = (14 - he) as u32;
        let round = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut q = m >> shift;
        if rem > round || (rem == round && (q & 1) == 1) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let rem = mant & 0x1fff;
    let mut q = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (q & 1) == 1) {
        q += 1;
        if q == 0x400 {
            let he = he + 1;
            if he >= 31 {
                return sign | 0x7c00;
            }
            return sign | ((he as u16) << 10);
        }
    }
    sign | ((he as u16) << 10) | (q as u16)
}

pub struct Tiled {
    pub data: Vec<u8>,
    pub htp_type: u32,
    pub nb: [u32; 4],
    pub size: usize,
}

pub fn tile_weight(ty: u32, ne: [u64; 4], raw: &[u8]) -> Tiled {
    assert!(is_tiled_weight_tensor(ty, ne), "not tileable: ty {ty} ne {ne:?}");
    let (htp_type, nb0): (u32, u64) = match ty {
        GGML_TYPE_F32 | GGML_TYPE_BF16 => (HTP_TYPE_F16, 2),
        GGML_TYPE_F16 => (HTP_TYPE_F16, 2),
        GGML_TYPE_Q8_0 => (HTP_TYPE_Q8_0, 34),
        GGML_TYPE_Q4_0 => (HTP_TYPE_Q4_0, 18),
        GGML_TYPE_Q5_K => (HTP_TYPE_Q5_K, 176),
        GGML_TYPE_IQ4_NL => (HTP_TYPE_IQ4_NL, 18),
        GGML_TYPE_IQ4_XS => (HTP_TYPE_IQ4_XS, 136),
        _ => panic!("unsupported tile type {ty}"),
    };

    let ne0_p = round_up(ne[0], 32);
    let ne1_p = round_up(ne[1], 32);
    let nb1 = tiled_row_size(ty, ne0_p);
    let nb2 = nb1 * ne1_p;
    let nb3 = nb2 * ne[2];
    let size = (nb3 * ne[3]) as usize;

    let n_k_tiles = (ne0_p / 32) as usize;
    let n_col_tiles = (ne1_p / 32) as usize;
    let slice_elems = (ne[1] * ne[0]) as usize;
    let n_slices = (ne[2] * ne[3]) as usize;

    let mut dst = vec![0u8; size];
    match ty {
        GGML_TYPE_Q8_0 => {
            let tile_size = TILE_SIZE_Q8_0;
            let row_stride_blocks = (ne[0] / 32) as usize;
            for s in 0..n_slices {
                let src_slice = &raw[s * slice_elems * 34 / 32..];
                let dst_slice = &mut dst[s * n_col_tiles * n_k_tiles * tile_size
                    ..(s + 1) * n_col_tiles * n_k_tiles * tile_size];
                for ct in 0..n_col_tiles {
                    for kt in 0..n_k_tiles {
                        let tile = &mut dst_slice[(ct * n_k_tiles + kt) * tile_size..][..tile_size];
                        let valid_kt = kt < row_stride_blocks;
                        for row in 0..32 {
                            let r = ct * 32 + row;
                            if r < ne[1] as usize && valid_kt {
                                let block_off = (r * row_stride_blocks + kt) * 34;
                                let b = &src_slice[block_off..block_off + 34];
                                for p in 0..8 {
                                    tile[p * 128 + row * 4..p * 128 + row * 4 + 4]
                                        .copy_from_slice(&b[2 + p * 4..2 + p * 4 + 4]);
                                }
                                tile[1024 + row * 2..1024 + row * 2 + 2].copy_from_slice(&b[0..2]);
                            }
                        }
                    }
                }
            }
        }
        GGML_TYPE_Q4_0 | GGML_TYPE_IQ4_NL => pack_4bit_tiles(&mut dst, raw, ne[0] as usize, ne[1] as usize, n_slices),
        GGML_TYPE_IQ4_XS => pack_iq4_xs_tiles(&mut dst, raw, ne[0] as usize, ne[1] as usize, n_slices),
        GGML_TYPE_Q5_K => pack_q5_k_tiles(&mut dst, raw, ne[0] as usize, ne[1] as usize, n_slices),
        GGML_TYPE_F16 => {
            pack_f16_tiles(&mut dst, raw, ne[0] as usize, ne[1] as usize, n_slices, false);
        }
        GGML_TYPE_F32 | GGML_TYPE_BF16 => {
            pack_f16_tiles(&mut dst, raw, ne[0] as usize, ne[1] as usize, n_slices, true);
        }
        _ => unreachable!(),
    }

    Tiled { data: dst, htp_type, nb: [nb0 as u32, nb1 as u32, nb2 as u32, nb3 as u32], size }
}

fn pack_f16_tiles(dst: &mut [u8], raw: &[u8], ne0: usize, ne1: usize, n_slices: usize, src_f32: bool) {
    let tile_size = TILE_SIZE_F16;
    let n_col_tiles = ne1.div_ceil(32);
    let n_k_tiles = ne0.div_ceil(32);
    let slice_bytes = ne0 * ne1 * if src_f32 { 4 } else { 2 };

    for s in 0..n_slices {
        let src = &raw[s * slice_bytes..];
        let dst_slice = &mut dst[s * n_col_tiles * n_k_tiles * tile_size..][..n_col_tiles * n_k_tiles * tile_size];
        for ct in 0..n_col_tiles {
            for kt in 0..n_k_tiles {
                let tile = &mut dst_slice[(ct * n_k_tiles + kt) * tile_size..][..tile_size];
                for cp in 0..16 {
                    let c0 = kt * 32 + cp * 2;
                    let c1 = c0 + 1;
                    for row in 0..32 {
                        let r = ct * 32 + row;
                        let mut v0 = 0u16;
                        let mut v1 = 0u16;
                        if r < ne1 {
                            let rp = r * ne0;
                            if c0 < ne0 {
                                v0 = get_f16(src, rp + c0, src_f32);
                            }
                            if c1 < ne0 {
                                v1 = get_f16(src, rp + c1, src_f32);
                            }
                        }
                        let o = (cp * 64 + row * 2) * 2;
                        tile[o..o + 2].copy_from_slice(&v0.to_le_bytes());
                        tile[o + 2..o + 4].copy_from_slice(&v1.to_le_bytes());
                    }
                }
            }
        }
    }
}

fn get_f16(src: &[u8], idx: usize, src_f32: bool) -> u16 {
    if src_f32 {
        let v = f32::from_le_bytes(src[idx * 4..idx * 4 + 4].try_into().unwrap());
        f32_to_f16(v)
    } else {
        u16::from_le_bytes(src[idx * 2..idx * 2 + 2].try_into().unwrap())
    }
}

/// 4 bit tile 的 512 B 平面（照 repack_4bit_wb_row：qs 是 16 字节 = 32 个 nibble）。
fn repack_4bit_wb_row(qs: &[u8], tile: &mut [u8], row: usize) {
    for j in 0..4 {
        tile[0 * 128 + row * 4 + j] = ((qs[4 + j] & 0x0F) << 4) | (qs[0 + j] & 0x0F);
        tile[1 * 128 + row * 4 + j] = ((qs[12 + j] & 0x0F) << 4) | (qs[8 + j] & 0x0F);
        tile[2 * 128 + row * 4 + j] = (qs[4 + j] & 0xF0) | (qs[0 + j] >> 4);
        tile[3 * 128 + row * 4 + j] = (qs[12 + j] & 0xF0) | (qs[8 + j] >> 4);
    }
}

/// Q4_0 / IQ4_NL：block = 18 B（f16 d + qs[16]），32 元素一组，行步长 (ne0/32)*18。
fn pack_4bit_tiles(dst: &mut [u8], raw: &[u8], ne0: usize, ne1: usize, n_slices: usize) {
    let tile_size = TILE_SIZE_4BIT;
    let n_col_tiles = ne1.div_ceil(32);
    let n_k_tiles = ne0 / 32;
    let slice_bytes = ne1 * n_k_tiles * 18;
    for s in 0..n_slices {
        let src = &raw[s * slice_bytes..];
        let dst_slice = &mut dst[s * n_col_tiles * n_k_tiles * tile_size..][..n_col_tiles * n_k_tiles * tile_size];
        for r in 0..ne1 {
            let (ct, row) = (r / 32, r % 32);
            for kt in 0..n_k_tiles {
                let tile = &mut dst_slice[(ct * n_k_tiles + kt) * tile_size..][..tile_size];
                let b = &src[(r * n_k_tiles + kt) * 18..][..18];
                repack_4bit_wb_row(&b[2..18], tile, row);
                tile[512 + row * 2..512 + row * 2 + 2].copy_from_slice(&b[0..2]);
            }
        }
    }
}

/// IQ4_XS：block = 136 B / 256 元素（d@0 f16、scales_h@2 u16、scales_l@4 [4]、qs@8 [128]），
/// tile 里按 IQ4_NL 存：每 32 元素的 qs 是 b.qs + kt_local*16，scale = f16(d * (ls - 32))。
fn pack_iq4_xs_tiles(dst: &mut [u8], raw: &[u8], ne0: usize, ne1: usize, n_slices: usize) {
    assert!(ne0 % 256 == 0, "IQ4_XS needs ne0 % 256 == 0, got {ne0}");
    let tile_size = TILE_SIZE_4BIT;
    let n_col_tiles = ne1.div_ceil(32);
    let n_k_tiles = ne0 / 32;
    let sb_per_row = ne0 / 256;
    let slice_bytes = ne1 * sb_per_row * 136;
    for s in 0..n_slices {
        let src = &raw[s * slice_bytes..];
        let dst_slice = &mut dst[s * n_col_tiles * n_k_tiles * tile_size..][..n_col_tiles * n_k_tiles * tile_size];
        for r in 0..ne1 {
            let (ct, row) = (r / 32, r % 32);
            for kt in 0..n_k_tiles {
                let b = &src[(r * sb_per_row + kt / 8) * 136..][..136];
                let ib = kt % 8;
                let d = f16_to_f32(&b[0..2]);
                let scales_h = u16::from_le_bytes([b[2], b[3]]);
                let lo = (b[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F;
                let hi = ((scales_h >> (2 * ib)) & 3) as u8;
                let ls = (lo | (hi << 4)) as i32 - 32;
                let tile = &mut dst_slice[(ct * n_k_tiles + kt) * tile_size..][..tile_size];
                repack_4bit_wb_row(&b[8 + ib * 16..][..16], tile, row);
                let sc = f32_to_f16(d * ls as f32);
                tile[512 + row * 2..512 + row * 2 + 2].copy_from_slice(&sc.to_le_bytes());
            }
        }
    }
}

fn f16_to_f32(v: &[u8]) -> f32 {
    let h = u16::from_le_bytes([v[0], v[1]]);
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut e = 127 - 14;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 0x1F {
        (sign << 31) | 0x7F80_0000 | (mant << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Q5_K：block = 176 B / 256 元素（d f16@0、dmin f16@2、scales[12]@4、qh[32]@16、qs[128]@48），
/// tile 768 B = 512 nibble 平面 + 64 f16（每行 scale 与 -min）@512 + 128 B qh 平面 @640。
fn pack_q5_k_tiles(dst: &mut [u8], raw: &[u8], ne0: usize, ne1: usize, n_slices: usize) {
    assert!(ne0 % 256 == 0, "Q5_K needs ne0 % 256 == 0, got {ne0}");
    let tile_size = TILE_SIZE_Q5_K;
    let n_col_tiles = ne1.div_ceil(32);
    let n_k_tiles = ne0 / 32;
    let sb_per_row = ne0 / 256;
    let slice_bytes = ne1 * sb_per_row * 176;
    for s in 0..n_slices {
        let src = &raw[s * slice_bytes..];
        let dst_slice = &mut dst[s * n_col_tiles * n_k_tiles * tile_size..][..n_col_tiles * n_k_tiles * tile_size];
        for r in 0..ne1 {
            let (ct, row) = (r / 32, r % 32);
            for kt in 0..n_k_tiles {
                let b = &src[(r * sb_per_row + kt / 8) * 176..][..176];
                let kl = kt % 8;
                let d = f16_to_f32(&b[0..2]);
                let dmin = f16_to_f32(&b[2..4]);
                let (sc, m) = k4_scale_min(&b[4..16], kl);
                let tile = &mut dst_slice[(ct * n_k_tiles + kt) * tile_size..][..tile_size];
                repack_k4_wb_row(&b[48 + (kl / 2) * 32..][..32], tile, row, kl % 2 != 0);
                let s0 = f32_to_f16(d * sc as f32);
                let s1 = f32_to_f16(-dmin * m as f32);
                tile[512 + row * 4..512 + row * 4 + 2].copy_from_slice(&s0.to_le_bytes());
                tile[512 + row * 4 + 2..512 + row * 4 + 4].copy_from_slice(&s1.to_le_bytes());
                // qh 平面：8 个 bit 压进 1 字节（g=0..7 → b.qh[4*g + j] 的第 kl 位）
                let hbit = 1u8 << kl;
                for j in 0..4 {
                    let mut v = 0u8;
                    for g in 0..8 {
                        if b[16 + 4 * g + j] & hbit != 0 {
                            v |= 1 << g;
                        }
                    }
                    tile[640 + row * 4 + j] = v;
                }
            }
        }
    }
}

/// get_scale_min_k4：6 bit scales/mins 的下标 kl（0..7）取值。
fn k4_scale_min(scales: &[u8], kl: usize) -> (u8, u8) {
    if kl < 4 {
        (scales[kl] & 63, scales[kl + 4] & 63)
    } else {
        (
            (scales[kl + 4] & 0x0F) | ((scales[kl - 4] >> 6) << 4),
            (scales[kl + 4] >> 4) | ((scales[kl] >> 6) << 4),
        )
    }
}

/// K-quant 4 bit 平面（照 repack_k4_wb_row：qs_sub 是 32 B，high 取高半字节）。
fn repack_k4_wb_row(qs_sub: &[u8], tile: &mut [u8], row: usize, high: bool) {
    let shift = if high { 4 } else { 0 };
    for p in 0..4 {
        for j in 0..4 {
            let lo = (qs_sub[p * 8 + j] >> shift) & 0x0F;
            let hi = (qs_sub[p * 8 + 4 + j] >> shift) & 0x0F;
            tile[p * 128 + row * 4 + j] = (hi << 4) | lo;
        }
    }
}
