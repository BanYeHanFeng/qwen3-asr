//! BPE 编码侧（只服务热词/context）：GPT-2 字节映射后贪心最长匹配，不走 merges。
//! 目的只是让模型「看到同样的文本」，不追求与官方 tiktoken 逐 token 相同。
//! 参与匹配的只有普通 token（id < N_BPE，且不是 `<|…>` / `<asr_text>` 形式的 special），
//! 所以普通文本拼不出 special token，不会破坏 prompt 结构。

use crate::detok::bytes_to_unicode;
use std::collections::HashMap;

/// Qwen3 词表：0..N_BPE 是字节级 BPE，其后是追加的 special token（口径同 detok.rs）。
pub const N_BPE: usize = 151643;

pub struct Tokenizer {
    map: HashMap<String, i32>,
    max_len: usize,
}

fn is_special(t: &str) -> bool {
    t.starts_with("<|") || t == "<asr_text>"
}

impl Tokenizer {
    pub fn new(tokens: Vec<String>) -> Tokenizer {
        let mut map = HashMap::new();
        let mut max_len = 1;
        for (i, t) in tokens.iter().enumerate().take(N_BPE) {
            if t.is_empty() || is_special(t) {
                continue;
            }
            max_len = max_len.max(t.chars().count());
            map.entry(t.clone()).or_insert(i as i32);
        }
        Tokenizer { map, max_len }
    }

    /// 文本 → token id（贪心最长匹配；单字节 token 兜底，总能覆盖所有输入）。
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let tab = bytes_to_unicode();
        let enc: String = text.bytes().map(|b| tab[b as usize]).collect();
        let cs: Vec<char> = enc.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < cs.len() {
            let lim = self.max_len.min(cs.len() - i);
            let mut hit: Option<(i32, usize)> = None;
            for l in (1..=lim).rev() {
                let s: String = cs[i..i + l].iter().collect();
                if let Some(&id) = self.map.get(&s) {
                    hit = Some((id, l));
                    break;
                }
            }
            match hit {
                Some((id, l)) => {
                    out.push(id);
                    i += l;
                }
                None => i += 1,
            }
        }
        out
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detok::Detok;

    const ZHONG: &str = "\u{e4}\u{b8}\u{143}"; // "中" 的 bytes_to_unicode 形式

    #[test]
    fn longest_match_round_trips() {
        let toks = vec!["h".to_string(), "i".into(), "hi".into(), ZHONG.into()];
        let t = Tokenizer::new(toks.clone());
        assert_eq!(t.encode("hi"), vec![2]);
        assert_eq!(t.encode("hi中"), vec![2, 3]);
        assert_eq!(t.encode("中hi"), vec![3, 2]);
        let d = Detok::new(toks);
        assert_eq!(d.decode(&t.encode("hi中")), "hi中");
    }

    #[test]
    fn specials_never_match() {
        let toks = vec!["<".to_string(), "hi".into(), "<asr_text>".into(), "<|im_end|>".into()];
        let t = Tokenizer::new(toks);
        assert_eq!(t.encode("<asr_text>"), vec![0], "只认普通 token，special 的两串都不参与匹配");
        assert_eq!(t.encode("<|im_end|>"), vec![0]);
    }
}
