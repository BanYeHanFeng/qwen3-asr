//! GGUF 读取（只读我们需要的：tensor 表、tokenizer 串、少量标量 kv，以及按需读 tensor payload）。

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF"

// ggml_type（值即 gguf 里的 type id）
pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_IQ4_NL: u32 = 20;
pub const GGML_TYPE_IQ4_XS: u32 = 23;
pub const GGML_TYPE_BF16: u32 = 30;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub ne: [u64; 4],
    pub ty: u32,
    pub offset: u64,
    pub size: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.ne[0] * self.ne[1] * self.ne[2] * self.ne[3]
    }
}

pub fn type_block(ty: u32) -> (u64, u64) {
    // (elems per block, bytes per block)
    match ty {
        GGML_TYPE_F32 => (1, 4),
        GGML_TYPE_F16 => (1, 2),
        GGML_TYPE_BF16 => (1, 2),
        GGML_TYPE_Q4_0 => (32, 18),
        GGML_TYPE_Q5_0 => (32, 22),
        GGML_TYPE_Q8_0 => (32, 34),
        GGML_TYPE_Q4_K => (256, 144),
        GGML_TYPE_Q5_K => (256, 176),
        GGML_TYPE_IQ4_NL => (32, 18),
        GGML_TYPE_IQ4_XS => (256, 136),
        _ => panic!("unsupported ggml type {ty}"),
    }
}

pub fn row_size(ty: u32, ne0: u64) -> u64 {
    let (be, bb) = type_block(ty);
    ne0.div_ceil(be) * bb
}

pub fn type_name(ty: u32) -> &'static str {
    match ty {
        GGML_TYPE_F32 => "f32",
        GGML_TYPE_F16 => "f16",
        GGML_TYPE_Q4_0 => "q4_0",
        GGML_TYPE_Q5_0 => "q5_0",
        GGML_TYPE_Q8_0 => "q8_0",
        GGML_TYPE_Q4_K => "q4_k",
        GGML_TYPE_Q5_K => "q5_k",
        GGML_TYPE_IQ4_NL => "iq4_nl",
        GGML_TYPE_IQ4_XS => "iq4_xs",
        GGML_TYPE_BF16 => "bf16",
        _ => "?",
    }
}

pub struct Gguf {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub tensors: Vec<TensorInfo>,
    pub index: HashMap<String, usize>,
    pub kv_int: HashMap<String, i64>,
    pub kv_str: HashMap<String, String>,
    pub tokens: Vec<String>,
}

struct Reader {
    r: BufReader<File>,
    pos: u64,
}

impl Reader {
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        self.r.read_exact(&mut v).expect("gguf read");
        self.pos += n as u64;
        v
    }
    fn u8(&mut self) -> u8 {
        self.bytes(1)[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.bytes(2).try_into().unwrap())
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.bytes(4).try_into().unwrap())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.bytes(8).try_into().unwrap())
    }
    fn str(&mut self) -> String {
        let n = self.u64() as usize;
        let b = self.bytes(n);
        String::from_utf8(b).expect("gguf string utf8")
    }
    fn skip_value(&mut self, ty: u32) {
        match ty {
            0 | 1 => {
                self.bytes(1);
            }
            2 | 3 => {
                self.bytes(2);
            }
            4 | 5 | 6 => {
                self.bytes(4);
            }
            7 => {
                self.bytes(1);
            }
            8 => {
                let n = self.u64() as usize;
                self.bytes(n);
            }
            9 => {
                let ety = self.u32();
                let n = self.u64();
                for _ in 0..n {
                    self.skip_value(ety);
                }
            }
            10 | 11 | 12 => {
                self.bytes(8);
            }
            _ => panic!("unknown gguf value type {ty}"),
        }
    }
}

impl Gguf {
    pub fn open(path: &str) -> Gguf {
        let f = File::open(path).unwrap_or_else(|e| panic!("open {path}: {e}"));
        let mut rd = Reader { r: BufReader::with_capacity(1 << 20, f), pos: 0 };

        let magic = rd.u32();
        assert_eq!(magic, GGUF_MAGIC, "not a gguf file: {path}");
        let version = rd.u32();
        let n_tensors = rd.u64();
        let n_kv = rd.u64();

        let mut kv_int = HashMap::new();
        let mut kv_str = HashMap::new();
        let mut tokens = Vec::new();
        let mut alignment = 32u64;

        for _ in 0..n_kv {
            let key = rd.str();
            let ty = rd.u32();
            match ty {
                8 => {
                    let s = rd.str();
                    kv_str.insert(key, s);
                }
                9 => {
                    // 数组：只保留 tokenizer.ggml.tokens
                    let ety = rd.u32();
                    let n = rd.u64();
                    if key == "tokenizer.ggml.tokens" {
                        assert_eq!(ety, 8, "tokens must be strings");
                        tokens.reserve(n as usize);
                        for _ in 0..n {
                            tokens.push(rd.str());
                        }
                    } else {
                        for _ in 0..n {
                            rd.skip_value(ety);
                        }
                    }
                }
                0 | 1 | 2 | 3 | 4 | 5 => {
                    let v = match ty {
                        0 => rd.u8() as i64,
                        1 => rd.u8() as i8 as i64,
                        2 => rd.u16() as i64,
                        3 => rd.u16() as i16 as i64,
                        4 => rd.u32() as i64,
                        5 => rd.u32() as i32 as i64,
                        _ => unreachable!(),
                    };
                    if key == "general.alignment" {
                        alignment = v as u64;
                    }
                    kv_int.insert(key, v);
                }
                _ => {
                    rd.skip_value(ty);
                }
            }
        }

        let mut tensors = Vec::with_capacity(n_tensors as usize);
        let mut index = HashMap::new();
        for i in 0..n_tensors as usize {
            let name = rd.str();
            let n_dims = rd.u32();
            assert!(n_dims <= 4, "tensor {name}: n_dims {n_dims}");
            let mut ne = [1u64; 4];
            for d in 0..n_dims as usize {
                ne[d] = rd.u64();
            }
            let ty = rd.u32();
            let offset = rd.u64();
            let size = (row_size(ty, ne[0]) * ne[1] * ne[2] * ne[3]) as usize;
            index.insert(name.clone(), i);
            tensors.push(TensorInfo { name, ne, ty, offset, size });
        }

        let align = alignment.max(1);
        let data_offset = rd.pos.div_ceil(align) * align;

        Gguf { version, alignment: align, data_offset, tensors, index, kv_int, kv_str, tokens }
    }

    pub fn find(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn read_tensor(&self, path: &str, idx: usize) -> Vec<u8> {
        let t = &self.tensors[idx];
        let mut f = File::open(path).unwrap_or_else(|e| panic!("open {path}: {e}"));
        f.seek(SeekFrom::Start(self.data_offset + t.offset)).expect("seek");
        let mut buf = vec![0u8; t.size];
        f.read_exact(&mut buf).unwrap_or_else(|e| panic!("read {}: {e}", t.name));
        buf
    }
}
