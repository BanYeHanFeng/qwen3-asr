//! GPT-2 字节级 BPE 反分词。Qwen3 词表里 0..151642 是字节编码的 BPE，
//! 其余为追加的 special token（`<|im_end|>` / `<asr_text>` …），字符不在字节表里 → 原样输出。

use std::collections::HashMap;

/// GPT-2 bytes_to_unicode：可打印字节映射到自身码点，其余按序映射到 256+。encode/decode 共用。
pub fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u8> = Vec::new();
    for b in 0..=255u8 {
        if (b'!'..=b'~').contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b) {
            bs.push(b);
        }
    }
    let mut cs: Vec<u32> = bs.clone().into_iter().map(|b| b as u32).collect();
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    assert_eq!(bs.len(), 256);
    let mut out = ['\0'; 256];
    for (&b, c) in bs.iter().zip(cs) {
        out[b as usize] = char::from_u32(c).unwrap();
    }
    out
}

pub struct Detok {
    tokens: Vec<String>,
    dec: HashMap<char, u8>,
}

impl Detok {
    pub fn new(tokens: Vec<String>) -> Detok {
        let dec = bytes_to_unicode().iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Detok { tokens, dec }
    }

    pub fn token(&self, id: i32) -> &str {
        self.tokens.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }

    /// 字节流累积后整体 UTF-8 解码（BPE 会把一个多字节字符切到多个 token 里）。
    pub fn decode(&self, ids: &[i32]) -> String {
        let mut out = String::new();
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            let s = self.token(id);
            if s.chars().all(|c| self.dec.contains_key(&c)) {
                bytes.extend(s.chars().map(|c| self.dec[&c]));
            } else {
                out += &String::from_utf8_lossy(&bytes);
                bytes.clear();
                out += s;
            }
        }
        out += &String::from_utf8_lossy(&bytes);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_bytes_and_specials() {
        let d = Detok::new(vec!["Ġthe".into(), "ä¸Ń".into(), "<asr_text>".into()]);
        assert_eq!(d.decode(&[0]), " the");
        assert_eq!(d.decode(&[1]), "中");
        assert_eq!(d.decode(&[2]), "<asr_text>");
        assert_eq!(d.decode(&[1, 0]), "中 the");
    }
}
