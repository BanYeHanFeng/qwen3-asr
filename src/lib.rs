pub mod audio;
pub mod clock;
pub mod config;
pub mod detok;
pub mod enc;
pub mod fastrpc;
pub mod gguf;
pub mod graph;
pub mod hotwords;
pub mod htp;
pub mod iface;
pub mod json;
pub mod kparams;
pub mod kpsolve;
pub mod llm;
pub mod log;
pub mod mel;
pub mod run;
pub mod serve;
pub mod session;
pub mod store;
pub mod sha256;
pub mod tile;
pub mod tokenizer;
pub mod wav;

/// 诊断日志（debug 级）：`{"ts":"…","event":"log","msg":"…"}`，见 `log`。
#[macro_export]
macro_rules! elog {
    ($($t:tt)*) => {
        if $crate::log::enabled($crate::log::Level::Debug) {
            $crate::log::text(&format!($($t)*));
        }
    };
}

/// 运维信息日志（info 级）。
#[macro_export]
macro_rules! einfo {
    ($($t:tt)*) => {
        if $crate::log::enabled($crate::log::Level::Info) {
            $crate::log::info(&format!($($t)*));
        }
    };
}

/// 错误日志（error 级）。
#[macro_export]
macro_rules! eerr {
    ($($t:tt)*) => {
        if $crate::log::enabled($crate::log::Level::Error) {
            $crate::log::error(&format!($($t)*));
        }
    };
}
