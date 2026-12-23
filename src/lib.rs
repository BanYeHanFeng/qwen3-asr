pub mod audio;
pub mod clock;
pub mod detok;
pub mod enc;
pub mod fastrpc;
pub mod gguf;
pub mod graph;
pub mod hotwords;
pub mod htp;
pub mod iface;
pub mod kparams;
pub mod kpsolve;
pub mod llm;
pub mod log;
pub mod mel;
pub mod run;
pub mod serve;
pub mod session;
pub mod sha256;
pub mod tile;
pub mod tokenizer;
pub mod wav;

/// 一行 JSON 日志（stderr）：`{"ts":"…","event":"log","msg":"…"}`，见 `log`。
#[macro_export]
macro_rules! elog {
    ($($t:tt)*) => { $crate::log::text(&format!($($t)*)) };
}
