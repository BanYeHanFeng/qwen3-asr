//! kparams 表：key = FNV-1a-64(opcode, params[16], src/dst 描述符)。
//! 表由 `kp-gen` 重建（编译期 include_bytes!）。

use crate::htp::*;

const TABLE: &[u8] = include_bytes!("kparams.bin");
const ENTRY: usize = 8 + 4 * HTP_OP_MAX_KERN_PARAMS;
const HEADER: usize = 12;

pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// 张量进 key 的描述符 6 元组：ty, flags, ne[4]；空槽用 ABSENT。
pub type KeyTensor = [u32; 6];
pub const ABSENT: KeyTensor = [u32::MAX; 6];

pub fn key_tensor(ty: u32, flags: u32, ne: [u32; 4]) -> KeyTensor {
    [ty, flags, ne[0], ne[1], ne[2], ne[3]]
}

/// GET_ROWS 的 kp 只依赖行字节数（src ne0）与取行数（dst ne1/idx ne0），与表高（src ne1）无关：
/// 全部 dump 里表高 1..288 的 kp 完全相同。故 GET_ROWS 的 src[0] 的 ne1..3 不进 key。
pub fn key_hash(opcode: u32, params: &[i32; HTP_OP_MAX_PARAMS], src: &[KeyTensor], dst: &[KeyTensor]) -> u64 {
    let mut buf = Vec::with_capacity(4 + 64 + 24 * (HTP_OP_MAX_INPUTS + HTP_OP_MAX_OUTPUTS));
    buf.extend_from_slice(&opcode.to_le_bytes());
    for p in params {
        buf.extend_from_slice(&p.to_le_bytes());
    }
    for k in 0..HTP_OP_MAX_INPUTS + HTP_OP_MAX_OUTPUTS {
        let t = if k < HTP_OP_MAX_INPUTS { src.get(k) } else { dst.get(k - HTP_OP_MAX_INPUTS) };
        let mut t = t.copied().unwrap_or(ABSENT);
        if opcode == HTP_OP_GET_ROWS && k == 0 {
            t[3] = 0;
            t[4] = 0;
            t[5] = 0;
        }
        for v in t {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    fnv1a64(&buf)
}

pub struct KpTable {
    off: usize,
    n: usize,
}

impl KpTable {
    pub fn new() -> KpTable {
        assert_eq!(&TABLE[0..4], b"QKPT", "bad kparams table");
        let n = u32::from_le_bytes(TABLE[8..12].try_into().unwrap()) as usize;
        assert_eq!(TABLE.len(), HEADER + n * ENTRY, "bad kparams table size");
        KpTable { off: HEADER, n }
    }

    pub fn get(&self, hash: u64) -> Option<[i32; HTP_OP_MAX_KERN_PARAMS]> {
        let (mut lo, mut hi) = (0usize, self.n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let e = self.off + mid * ENTRY;
            let h = u64::from_le_bytes(TABLE[e..e + 8].try_into().unwrap());
            if h == hash {
                let mut kp = [0i32; HTP_OP_MAX_KERN_PARAMS];
                for (i, v) in kp.iter_mut().enumerate() {
                    *v = i32::from_le_bytes(TABLE[e + 8 + i * 4..e + 12 + i * 4].try_into().unwrap());
                }
                return Some(kp);
            }
            if h < hash {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        None
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn entries(&self) -> impl Iterator<Item = (u64, [i32; HTP_OP_MAX_KERN_PARAMS])> + '_ {
        (0..self.n).map(move |i| {
            let e = self.off + i * ENTRY;
            let h = u64::from_le_bytes(TABLE[e..e + 8].try_into().unwrap());
            let mut kp = [0i32; HTP_OP_MAX_KERN_PARAMS];
            for (j, v) in kp.iter_mut().enumerate() {
                *v = i32::from_le_bytes(TABLE[e + 8 + j * 4..e + 12 + j * 4].try_into().unwrap());
            }
            (h, kp)
        })
    }
}

/// 写 QKPT v2 表（hash 升序）。`entries` 必须已按 hash 排好。
pub fn write_table(path: &str, entries: &[(u64, [i32; HTP_OP_MAX_KERN_PARAMS])]) {
    let mut blob = Vec::with_capacity(12 + entries.len() * (8 + 4 * HTP_OP_MAX_KERN_PARAMS));
    blob.extend_from_slice(b"QKPT");
    blob.extend_from_slice(&2u32.to_le_bytes());
    blob.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (h, kp) in entries {
        blob.extend_from_slice(&h.to_le_bytes());
        for v in kp {
            blob.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, blob).unwrap_or_else(|e| panic!("write {path}: {e}"));
}
