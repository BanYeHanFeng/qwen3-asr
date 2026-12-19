//! encoder 设备侧运行器：mmproj 权重 + compute + io（mel 窗 + f16 mask）三个 buffer，
//! 一次提交 = 一窗（≤800 帧 → projected [2048,104]）。

use crate::graph::{self, Batch, EncoderGraph};
use crate::kparams::KpTable;
use crate::session::{Buffer, Session};

/// 一窗的输出列数（图固定 104 token，见 `graph::ENC_TOK`）。
pub const ENC_TOK: usize = graph::ENC_TOK as usize;

pub struct EncoderDev {
    pub w: Buffer,
    pub c: Buffer,
    pub io: Buffer,
    graph: EncoderGraph,
    batch: Batch,
}

impl EncoderDev {
    pub fn new(sess: &mut Session, mmproj: &str, kp: &KpTable) -> EncoderDev {
        let mut ws = graph::WeightSet::new();
        ws.add_gguf(mmproj);
        let graph = graph::build_encoder(&ws, kp);
        graph.built.require_kp();
        let mut w = Buffer::new(&sess.drv, sess.domain_id, ws.data.len(), true).expect("alloc encoder weights");
        w.as_mut_slice()[..ws.data.len()].copy_from_slice(&ws.data);
        let mut c = Buffer::new(&sess.drv, sess.domain_id, graph.built.compute_bytes as usize, true)
            .expect("alloc encoder compute");
        c.as_mut_slice().fill(0);
        let mut io = Buffer::new(&sess.drv, sess.domain_id, (graph::ENC_MEL_BYTES + graph::ENC_MASK_BYTES) as usize, true)
            .expect("alloc encoder io");
        io.as_mut_slice().fill(0);
        let batch = Batch::new(&graph.built, &[&w, &c, &io]);
        EncoderDev { w, c, io, graph, batch }
    }

    /// 一窗：mel [128,800]（mel-major，零补齐）+ 本窗真实 token 数 `n_real`（≤ENC_TOK）。
    /// 返回 projected [2048, ENC_TOK]，列主序（前 n_real 列有效）。
    pub fn run(&mut self, sess: &mut Session, mel_win: &[f32], n_real: usize) -> Vec<f32> {
        assert_eq!(mel_win.len(), graph::ENC_MEL_BYTES as usize / 4, "mel window size");
        assert!(n_real <= ENC_TOK, "n_real {n_real} > {ENC_TOK}");
        let io = self.io.as_mut_slice();
        let mb: Vec<u8> = mel_win.iter().flat_map(|v| v.to_le_bytes()).collect();
        io[..mb.len()].copy_from_slice(&mb);
        let mo = graph::ENC_MEL_BYTES as usize;
        for i in 0..ENC_TOK {
            for j in 0..ENC_TOK {
                let v: u16 = if j < n_real { 0 } else { 0xfc00 };
                let o = mo + (i * ENC_TOK + j) * 2;
                io[o..o + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        self.batch.run(sess);
        let po = self.graph.proj_off as usize;
        let n = ENC_TOK * graph::ENC_PROJ as usize * 4;
        self.c.as_slice()[po..po + n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }
}
