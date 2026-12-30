use qwen3_asr::gguf::*;
use qwen3_asr::enc::EncoderDev;
use qwen3_asr::graph;
use qwen3_asr::htp::*;
use qwen3_asr::llm::{argmax, DraftDev, LlmDev, Row};
use qwen3_asr::session::{Buffer, Session, SessionConfig};
use qwen3_asr::sha256;
use qwen3_asr::tile;
use std::io::Read;

fn read_file(path: &str) -> Vec<u8> {
    let mut f = std::fs::File::open(path).unwrap_or_else(|e| panic!("open {path}: {e}"));
    let mut v = Vec::new();
    f.read_to_end(&mut v).unwrap_or_else(|e| panic!("read {path}: {e}"));
    v
}

fn write_file(path: &str, data: &[u8]) {
    std::fs::write(path, data).unwrap_or_else(|e| panic!("write {path}: {e}"));
}

struct Dump {
    bufs: Vec<HtpBufDesc>,
    tensors: Vec<HtpTensor>,
    ops: Vec<HtpOpDesc>,
}

fn parse_dump(data: &[u8]) -> Dump {
    assert!(data.len() >= 32, "dump too small");
    let hdr = &data[..32];
    let magic = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
    assert_eq!(magic, 0x4854_5042, "bad dump magic");
    let n_bufs = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
    let n_tensors = u32::from_le_bytes(hdr[20..24].try_into().unwrap()) as usize;
    let n_ops = u32::from_le_bytes(hdr[24..28].try_into().unwrap()) as usize;
    let mut off = 32usize;

    let mut bufs = Vec::with_capacity(n_bufs);
    for _ in 0..n_bufs {
        let b = &data[off..off + 24];
        bufs.push(HtpBufDesc {
            base: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            size: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            flags: u32::from_le_bytes(b[16..20].try_into().unwrap()),
            fd: u32::from_le_bytes(b[20..24].try_into().unwrap()),
        });
        off += 24;
    }
    let mut tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let t = &data[off..off + 56];
        let mut ne = [0u32; 4];
        let mut nb = [0u32; 4];
        for i in 0..4 {
            ne[i] = u32::from_le_bytes(t[24 + i * 4..28 + i * 4].try_into().unwrap());
            nb[i] = u32::from_le_bytes(t[40 + i * 4..44 + i * 4].try_into().unwrap());
        }
        tensors.push(HtpTensor {
            data: u64::from_le_bytes(t[0..8].try_into().unwrap()),
            size: u32::from_le_bytes(t[8..12].try_into().unwrap()),
            flags: u32::from_le_bytes(t[12..16].try_into().unwrap()),
            ty: u32::from_le_bytes(t[16..20].try_into().unwrap()),
            bi: u16::from_le_bytes(t[20..22].try_into().unwrap()),
            ti: u16::from_le_bytes(t[22..24].try_into().unwrap()),
            ne,
            nb,
        });
        off += 56;
    }
    let mut ops = Vec::with_capacity(n_ops);
    for _ in 0..n_ops {
        let o = &data[off..off + 232];
        let mut params = [0i32; 16];
        let mut kernel_params = [0i32; 32];
        let mut src = [0xffffu16; 10];
        let mut dst = [0xffffu16; 4];
        for i in 0..16 {
            params[i] = i32::from_le_bytes(o[8 + i * 4..12 + i * 4].try_into().unwrap());
        }
        for i in 0..32 {
            kernel_params[i] = i32::from_le_bytes(o[72 + i * 4..76 + i * 4].try_into().unwrap());
        }
        for i in 0..10 {
            src[i] = u16::from_le_bytes(o[200 + i * 2..202 + i * 2].try_into().unwrap());
        }
        for i in 0..4 {
            dst[i] = u16::from_le_bytes(o[220 + i * 2..222 + i * 2].try_into().unwrap());
        }
        ops.push(HtpOpDesc {
            opcode: u32::from_le_bytes(o[0..4].try_into().unwrap()),
            flags: u32::from_le_bytes(o[4..8].try_into().unwrap()),
            params,
            kernel_params,
            src,
            dst,
            pad: [0; 2],
        });
        off += 232;
    }
    Dump { bufs, tensors, ops }
}

fn cmd_probe() {
    let sess = Session::open(SessionConfig::default()).expect("open session");
    println!(
        "session: domain {} queue_id {} hwinfo threads {} hvx {} hmx {} vtcm {} MB -> n_hvx {} n_hmx {} vtcm {} max_vmem {}",
        sess.domain_id,
        sess.queue_id,
        sess.hw.n_threads,
        sess.hw.n_hvx,
        sess.hw.n_hmx,
        sess.hw.vtcm_size / (1024 * 1024),
        sess.n_hvx,
        sess.n_hmx,
        sess.vtcm_size,
        sess.max_vmem
    );
    let ok = sess.hw.n_threads == 8
        && sess.hw.n_hvx == 6
        && sess.hw.n_hmx == 1
        && sess.hw.vtcm_size == 8 * 1024 * 1024;
    println!("hwinfo fingerprint: {}", if ok { "OK" } else { "MISMATCH" });
}

fn cmd_s10(dump_path: &str, weight_path: &str, act_path: &str, out_path: &str) {
    let dump = parse_dump(&read_file(dump_path));
    let weight = read_file(weight_path);
    let act = read_file(act_path);
    println!(
        "dump: {} bufs, {} tensors, {} ops",
        dump.bufs.len(),
        dump.tensors.len(),
        dump.ops.len()
    );
    for (i, b) in dump.bufs.iter().enumerate() {
        println!("buf{}: size {} flags {}", i, b.size, b.flags);
    }
    for (i, t) in dump.tensors.iter().enumerate() {
        println!(
            "tensor{}: ty {} flags {} bi {} data {} size {} ne {:?} nb {:?}",
            i, t.ty, t.flags, t.bi, t.data, t.size, t.ne, t.nb
        );
    }
    for (i, o) in dump.ops.iter().enumerate() {
        println!(
            "op{}: opcode {} flags {} params {:?} src {:?} dst {:?}",
            i, o.opcode, o.flags, &o.params[..8], o.src, o.dst
        );
    }
    assert_eq!(dump.ops.len(), 1, "s10 replays a single-op batch");

    let mut sess = Session::open(SessionConfig::default()).expect("open session");

    // 每个 dump buffer 建一个自己的 buffer，内容按 tensor 描述填
    let mut bufs: Vec<Buffer> = Vec::new();
    for b in &dump.bufs {
        let mut buf = Buffer::new(&sess.drv, sess.domain_id, b.size as usize, true).expect("alloc buffer");
        buf.as_mut_slice().fill(0);
        bufs.push(buf);
    }
    // 重量 tensor（Q8_0）与激活 tensor（F32）按 dump 的 bi/data 偏移写入
    let op = &dump.ops[0];
    let w_idx = op.src[0] as usize;
    let a_idx = op.src[1] as usize;
    let d_idx = op.dst[0] as usize;
    let tw = &dump.tensors[w_idx];
    let ta = &dump.tensors[a_idx];
    let td = &dump.tensors[d_idx];
    assert_eq!(tw.ty, HTP_TYPE_Q8_0, "expected Q8_0 weight");
    bufs[tw.bi as usize].as_mut_slice()[tw.data as usize..tw.data as usize + weight.len()]
        .copy_from_slice(&weight);
    bufs[ta.bi as usize].as_mut_slice()[ta.data as usize..ta.data as usize + act.len()]
        .copy_from_slice(&act);

    let n_bufs = dump.bufs.len();
    let n_tensors = dump.tensors.len();
    let n_ops = dump.ops.len();
    let b_size = 24 * n_bufs;
    let t_size = 56 * n_tensors;
    let o_size = 232 * n_ops;
    let msg_len = b_size + t_size + o_size;
    assert!(msg_len <= sess.msg.size, "message too big");

    let mut my_bufs = dump.bufs.clone();
    for (i, b) in my_bufs.iter_mut().enumerate() {
        b.base = bufs[i].base as u64;
        b.fd = bufs[i].fd as u32;
        b.size = bufs[i].size as u64;
        b.flags = 0;
    }
    {
        let m = sess.msg.as_mut_slice();
        for (i, b) in my_bufs.iter().enumerate() {
            m[i * 24..i * 24 + 24].copy_from_slice(unsafe {
                std::slice::from_raw_parts(b as *const HtpBufDesc as *const u8, 24)
            });
        }
        let t_off = b_size;
        for (i, t) in dump.tensors.iter().enumerate() {
            m[t_off + i * 56..t_off + i * 56 + 56].copy_from_slice(unsafe {
                std::slice::from_raw_parts(t as *const HtpTensor as *const u8, 56)
            });
        }
        let o_off = b_size + t_size;
        m[o_off..o_off + 232].copy_from_slice(unsafe {
            std::slice::from_raw_parts(&dump.ops[0] as *const HtpOpDesc as *const u8, 232)
        });
    }

    let t0 = std::time::Instant::now();
    let rsp = sess
        .submit(0, msg_len, n_bufs as u32, n_tensors as u32, n_ops as u32)
        .expect("submit op batch");
    println!("rsp: seq {} usecs {} ops {} status {}", rsp.seq, rsp.usecs, rsp.n_ops, rsp.status);
    println!("wall: {:?}", t0.elapsed());

    let out = &bufs[td.bi as usize].as_slice()[td.data as usize..td.data as usize + td.size as usize];
    write_file(out_path, out);
    let floats: Vec<f32> = out.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    println!("out: {} floats, first {:.6} last {:.6}", floats.len(), floats[0], floats[floats.len() - 1]);
}

fn cmd_s11_sha(gguf_path: &str, out_path: Option<&str>) {
    let g = Gguf::open(gguf_path);
    println!(
        "gguf {} v{} tensors {} tokens {}",
        gguf_path,
        g.version,
        g.tensors.len(),
        g.tokens.len()
    );
    let mut lines = Vec::new();
    let mut n_tiled = 0;
    let mut n_raw = 0;
    let mut tiled_bytes = 0usize;
    for (i, t) in g.tensors.iter().enumerate() {
        let raw = g.read_tensor(gguf_path, i);
        if tile::is_tiled_weight_tensor(t.ty, t.ne) {
            let tl = tile::tile_weight(t.ty, t.ne, &raw);
            let h = sha256::sha256(&tl.data);
            n_tiled += 1;
            tiled_bytes += tl.size;
            lines.push(format!(
                "{} size {} type {} flags 3 ne {} {} {} {} sha256 {}",
                t.name,
                tl.size,
                tl.htp_type,
                t.ne[0],
                t.ne[1],
                t.ne[2],
                t.ne[3],
                sha256::hex(&h)
            ));
        } else {
            let h = sha256::sha256(&raw);
            n_raw += 1;
            lines.push(format!(
                "{} size {} type {} flags 1 ne {} {} {} {} sha256 {}",
                t.name,
                t.size,
                t.ty,
                t.ne[0],
                t.ne[1],
                t.ne[2],
                t.ne[3],
                sha256::hex(&h)
            ));
        }
    }
    println!("tiled {} raw {} tiled_bytes {}", n_tiled, n_raw, tiled_bytes);
    if let Some(p) = out_path {
        write_file(p, lines.join("\n").as_bytes());
        println!("wrote {p}");
    }
}

fn cmd_s11_tile(gguf_path: &str, name: &str, out_path: &str) {
    let g = Gguf::open(gguf_path);
    let idx = *g.index.get(name).unwrap_or_else(|| panic!("no tensor {name}"));
    let t = &g.tensors[idx];
    let raw = g.read_tensor(gguf_path, idx);
    let tl = tile::tile_weight(t.ty, t.ne, &raw);
    write_file(out_path, &tl.data);
    println!("{} ty {} htp {} size {} ne {:?} nb {:?}", name, t.ty, tl.htp_type, tl.size, t.ne, tl.nb);
}


fn read_mel_ref(path: &str) -> (usize, usize, usize, Vec<f32>) {
    let r = read_file(path);
    let h: Vec<i32> = r[..24].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    let v: Vec<f32> = r[24..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    (h[0] as usize, h[1] as usize, h[2] as usize, v)
}

fn cmd_s12_mel(wav: &str, ref_path: &str) {
    let s = qwen3_asr::wav::read_wav(wav).expect("read wav");
    let m = qwen3_asr::mel::mel_compute(&s);
    let (n_mel, n_len, n_eff, rv) = read_mel_ref(ref_path);
    if let Ok(p) = std::env::var("MEL_OUT") {
        let mut b = Vec::new();
        for v in &m.data {
            b.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&p, &b).unwrap();
    }
    println!(
        "ours n_len {} n_eff {} | ref n_mel {} n_len {} n_eff {}",
        m.n_len, m.n_eff, n_mel, n_len, n_eff
    );
    assert_eq!(n_mel, qwen3_asr::mel::N_MEL);
    assert_eq!(n_len, m.n_len, "n_len mismatch");
    assert_eq!(n_eff, m.n_eff, "n_eff mismatch");
    let mut maxd = 0f32;
    let mut argmax = 0usize;
    for (i, (a, b)) in m.data.iter().zip(rv.iter()).enumerate() {
        let d = (a - b).abs();
        if d > maxd {
            maxd = d;
            argmax = i;
        }
    }
    println!(
        "mel diff over {}: max abs {:.3e} at {} (ours {:.6} ref {:.6})",
        m.data.len(),
        maxd,
        argmax,
        m.data[argmax],
        rv[argmax]
    );
}

/// encoder 单窗门：wav（或 mel dump）→ projected [2048,104]，与 A 的 tensor_projected 对拍。
fn cmd_s12_enc(mmproj: &str, input: &str, ref_path: &str, out_path: &str) {
    let (melw, n_real) = if input.ends_with(".bin") {
        let (_, _, n_eff, v) = read_mel_ref(input);
        let n_frames = n_eff.min(qwen3_asr::mel::WIN_FRAMES);
        let mut out = vec![0f32; 128 * qwen3_asr::mel::WIN_FRAMES];
        for m in 0..128 {
            for t in 0..n_frames {
                out[m * qwen3_asr::mel::WIN_FRAMES + t] = v[m * n_eff + t];
            }
        }
        (out, qwen3_asr::mel::tokens_for_frames(n_frames))
    } else {
        let s = qwen3_asr::wav::read_wav(input).expect("read wav");
        let mel = qwen3_asr::mel::mel_compute(&s);
        let n_frames = mel.n_eff.min(qwen3_asr::mel::WIN_FRAMES);
        (qwen3_asr::mel::mel_window(&mel, 0), qwen3_asr::mel::tokens_for_frames(n_frames))
    };
    println!("n_real {n_real} tokens");
    let kp = qwen3_asr::kparams::KpTable::new();
    let mut sess = Session::open(SessionConfig { msg_size: 8 * 1024 * 1024 - 8192 }).expect("open session");
    let mut enc = EncoderDev::new(&mut sess, mmproj, &kp);
    let n_hvx = sess.n_hvx;
    println!("session n_hvx {n_hvx} max_vmem {}", sess.max_vmem);
    let t0 = std::time::Instant::now();
    let outv = enc.run(&mut sess, &melw, n_real);
    println!("encoder window: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    let out_bytes: Vec<u8> = outv.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_file(out_path, &out_bytes);

    let rv: Vec<f32> = read_file(ref_path).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let n_cols = rv.len() / 2048;
    println!("ref cols {n_cols} (n_real {n_real})");
    let mut maxd = 0f32;
    let mut arg = (0usize, 0usize);
    for j in 0..n_cols.min(n_real) {
        for i in 0..2048 {
            let d = (outv[j * 2048 + i] - rv[j * 2048 + i]).abs();
            if d > maxd {
                maxd = d;
                arg = (j, i);
            }
        }
    }
    println!("projected diff over [2048,{n_cols}]: max abs {:.3e} at (row {}, col {})", maxd, arg.1, arg.0);
}

fn dump_ops(built: &graph::Built, path: &str, ws: Option<&graph::WeightSet>) {
    let mut out = String::new();
    for (i, o) in built.ops.iter().enumerate() {
        let par: Vec<String> = o.params.iter().take(8).map(|v| v.to_string()).collect();
        out += &format!("op {} code {}", i, o.opcode);
        out += &format!(" params {}", par.join(" "));
        out += " kp";
        for k in o.kernel_params.iter().take(32) {
            out += &format!(" {:08x}", *k as u32);
        }
        for (tag, slots) in [("src", &o.src[..]), ("dst", &o.dst[..])] {
            out += &format!(" {tag}");
            for &s in slots {
                if s == 0xffff {
                    continue;
                }
                let t = built.tensors[s as usize];
                out += &format!(
                    " {}:{}:{}:{}:{}:{}:{}:{}:{}:{}",
                    s, t.ty, t.ne[0], t.ne[1], t.ne[2], t.ne[3], t.nb[0], t.nb[1], t.nb[2], t.nb[3]
                );
                if t.flags != 0 {
                    out += &format!(":f{}", t.flags);
                }
                let bid = built.bufs[t.buf as usize];
                out += &format!(":sz{}:@{bid}+{}", graph::tensor_bytes(&t), t.off);
                if bid == graph::BUF_W {
                    if let Some(n) = ws.and_then(|w| w.off2name.get(&t.off)) {
                        out += &format!(":{n}");
                    }
                }
            }
        }
        out += "\n";
    }
    std::fs::write(path, out).unwrap();
}

/// 只构图不碰设备（host 可跑）：输出 op 表文本，供与 A 的 dump 逐 op 比对。
/// kind = `enc`（gguf 给 mmproj）| `prefill:L` | `decode` | `verify`（m=8、n_kv=256 的投机校验图）。
fn cmd_s13_ops(gguf: &str, kind: &str, l: u32, out: &str) {
    let kp = qwen3_asr::kparams::KpTable::new();
    let nkv = if l > 0 { l } else { graph::LLM_CTX };
    if kind == "draft-inject" || kind == "draft-inject8" || kind == "draft-main" {
        let draft = std::env::var("DRAFT_GGUF").expect("draft 图需要 DRAFT_GGUF=<draft.gguf>");
        let mut dws = graph::WeightSet::new();
        qwen3_asr::llm::add_draft_weights(&mut dws, &draft);
        let mut hws = graph::WeightSet::new();
        hws.add_one(gguf, "output.weight");
        let built = match kind {
            "draft-inject" => graph::build_draft_inject(&dws, &kp, graph::D_INJ_M).built,
            "draft-inject8" => graph::build_draft_inject(&dws, &kp, graph::D_INJ_M8).built,
            _ => graph::build_draft_main(&dws, &hws, &kp, nkv).built,
        };
        built.require_kp();
        let tag = if kind == "draft-main" { format!("draft-main:{nkv}") } else { kind.to_string() };
        println!("{tag}: {} tensors, {} ops, compute {} bytes", built.tensors.len(), built.ops.len(), built.compute_bytes);
        dump_ops(&built, out, Some(&dws));
        return;
    }
    let mut ws = graph::WeightSet::new();
    ws.add_gguf(gguf);
    let built = if kind == "enc" {
        graph::build_encoder(&ws, &kp).built
    } else if kind == "decode" {
        graph::build_decode(&ws, &kp, nkv).built
    } else if kind == "verify" {
        graph::build_verify(&ws, &kp, graph::LLM_VERIFY_M, 256).built
    } else {
        graph::build_prefill(&ws, &kp, l).built
    };
    built.require_kp();
    let tag = match kind {
        "prefill" => format!("prefill:{l}"),
        "decode" => format!("decode:{nkv}"),
        _ => kind.to_string(),
    };
    println!("{tag}: {} tensors, {} ops, compute {} bytes", built.tensors.len(), built.ops.len(), built.compute_bytes);
    dump_ops(&built, out, Some(&ws));
}

/// 热词分词门：`tok <llm.gguf> <文本>...` 打印 token id 与 decode 往返（验证 encode ↔ detok 自洽）。
fn cmd_tok(args: &[String]) {
    if args.len() < 2 {
        qwen3_asr::eerr!("usage: qwen3-asr tok <llm.gguf> <文本>...");
        std::process::exit(1);
    }
    let tokens = Gguf::open(&args[0]).tokens;
    let tok = qwen3_asr::tokenizer::Tokenizer::new(tokens.clone());
    let detok = qwen3_asr::detok::Detok::new(tokens);
    for t in &args[1..] {
        let ids = tok.encode(t);
        let back = detok.decode(&ids);
        println!("{t}\n  {} tokens {:?}\n  往返: {} ({})", ids.len(), ids, back, if back == *t { "一致" } else { "不一致" });
    }
}

/// 主线 CLI：run <llm.gguf> <mmproj.gguf> <audio>... [--max-tokens N] [--out text] [--hotwords 文本] [--config 配置.json]
/// stdout = 转写文本（单文件一行文本，多文件 `<path>\t<text>`）；诊断与含 `<asr_text>` 的原文走 stderr。
/// 配置文件只取 `log` 段（见 config.rs）。
fn cmd_run(args: &[String]) {
    let mut pos: Vec<&str> = Vec::new();
    let mut max_tokens = 512usize;
    let mut out: Option<&str> = None;
    let mut hotwords = String::new();
    let mut config_path: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--max-tokens" | "--out" | "--hotwords" | "--config" => {
                i += 1;
                let v = args.get(i).unwrap_or_else(|| panic!("{a} needs a value"));
                match a {
                    "--max-tokens" => max_tokens = v.parse().expect("--max-tokens N"),
                    "--hotwords" => hotwords = v.clone(),
                    "--config" => config_path = Some(v.clone()),
                    _ => out = Some(v),
                }
            }
            _ if a.starts_with("--") => panic!("unknown option {a}"),
            _ => pos.push(a),
        }
        i += 1;
    }
    let (cfg, cfg_path) = qwen3_asr::config::load(config_path.as_deref()).unwrap_or_else(|e| panic!("{e}"));
    qwen3_asr::log::init(&cfg.log);
    qwen3_asr::config::announce(&cfg, cfg_path.as_deref(), false);
    if pos.len() < 3 {
        qwen3_asr::eerr!("usage: qwen3-asr run <llm.gguf> <mmproj.gguf> <audio>... [--max-tokens N] [--out text] [--hotwords 文本] [--config 配置.json]");
        std::process::exit(1);
    }
    let (llm, mmproj, files) = (pos[0], pos[1], &pos[2..]);
    let multi = files.len() > 1;
    let mut asr: Option<qwen3_asr::run::Asr> = None;
    for f in files {
        let prep = qwen3_asr::audio::prepare(f);
        if let Some(why) = prep.skip {
            qwen3_asr::einfo!("run: {f}: 跳过（{why}）");
            println!("{}", if multi { format!("{f}\t") } else { String::new() });
            continue;
        }
        let asr = asr.get_or_insert_with(|| qwen3_asr::run::Asr::new(llm, mmproj));
        let mut texts: Vec<String> = Vec::new();
        for (ci, chunk) in prep.chunks.iter().enumerate() {
            if prep.chunks.len() > 1 {
                qwen3_asr::elog!("run: {f}: 段 {ci}/{} ({:.2} s)", prep.chunks.len(), chunk.len() as f64 / 16000.0);
            }
            let (_ids, raw) = asr.transcribe(chunk, max_tokens, &hotwords);
            texts.push(qwen3_asr::run::body(&raw));
        }
        let text = qwen3_asr::run::join_texts(&texts);
        if let Some(p) = out {
            write_file(p, text.as_bytes());
        }
        println!("{}", if multi { format!("{f}\t{text}") } else { text });
    }
}


/// 主线 HTTP：serve <llm.gguf> <mmproj.gguf> [--host 127.0.0.1] [--port 8080] [--max-tokens N]
///            [--hotwords 文本] [--hotwords-file 热词.json] [--config 配置.json]（热词 = 官方 context，塞 system turn；
///            JSON 是 `{"words":["词1","词2"],"context":"整段文本"}`，每请求重读，改文件即生效）
/// 不给模型路径时取 `$QWEN3_ASR_MODELS/{Qwen3-ASR-1.7B-IQ4_XS.gguf,mmproj-Qwen3-ASR-1.7B-Q8_0.gguf}`（kp 表只覆盖 IQ4_XS 主模型）。
/// 配置文件读 `log`（开关/级别/文件）与 `audio_store`（训练语音落盘）两段，见 config.rs。
fn cmd_serve(args: &[String]) {
    let mut pos: Vec<&str> = Vec::new();
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let mut max_tokens = 512usize;
    let mut hotwords: Option<String> = None;
    let mut hotwords_file: Option<String> = None;
    let mut config_path: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--host" | "--port" | "--max-tokens" | "--hotwords" | "--hotwords-file" | "--config" => {
                i += 1;
                let v = args.get(i).unwrap_or_else(|| panic!("{a} needs a value"));
                match a {
                    "--host" => host = v.clone(),
                    "--port" => port = v.parse().expect("--port N"),
                    "--hotwords" => hotwords = Some(v.clone()),
                    "--hotwords-file" => hotwords_file = Some(v.clone()),
                    "--config" => config_path = Some(v.clone()),
                    _ => max_tokens = v.parse().expect("--max-tokens N"),
                }
            }
            _ if a.starts_with("--") => panic!("unknown option {a}"),
            _ => pos.push(a),
        }
        i += 1;
    }
    let (cfg, cfg_path) = qwen3_asr::config::load(config_path.as_deref()).unwrap_or_else(|e| panic!("{e}"));
    qwen3_asr::log::init(&cfg.log);
    qwen3_asr::config::announce(&cfg, cfg_path.as_deref(), true);
    let (llm, mmproj) = match pos.len() {
        2 => (pos[0].to_string(), pos[1].to_string()),
        0 => {
            let d = std::env::var("QWEN3_ASR_MODELS")
                .unwrap_or_else(|_| panic!("usage: qwen3-asr serve <llm.gguf> <mmproj.gguf> [--port 8080] [--config 配置.json] 或者设 QWEN3_ASR_MODELS"));
            (format!("{d}/Qwen3-ASR-1.7B-IQ4_XS.gguf"), format!("{d}/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf"))
        }
        _ => panic!("serve 要 0 或 2 个位置参数（<llm.gguf> <mmproj.gguf>）"),
    };
    qwen3_asr::serve::serve(
        &llm,
        &mmproj,
        &qwen3_asr::serve::ServeOpts {
            host,
            port,
            max_tokens,
            hotwords,
            hotwords_file,
            store: qwen3_asr::store::Store::new(&cfg.audio_store),
        },
    );
}

/// 确定性门：同一 prefill（`dec` 时每轮中间插一次 decode）连跑 N 轮，逐字节比 logits 与
/// 计算 buffer。buffer 只比「该 op 独占写到的字节」（dst 减去所有后续 op 的 dst），差异能落到具体 op。
fn cmd_s16_diff(llm: &str, tokens_path: &str, rounds: usize, dec: bool) {
    let toks: Vec<i32> = read_file(tokens_path).chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut sess = Session::open(SessionConfig { msg_size: 8 * 1024 * 1024 - 8192 }).expect("open session");
    let mut dev = LlmDev::new(&mut sess, llm);
    let rows: Vec<Row> = toks.iter().map(|&t| Row::Tok(t)).collect();
    let l = LlmDev::bucket(toks.len());
    let g = dev.prefill_graph(l);
    let nbytes = g.built.compute_bytes as usize;
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut opinfo: Vec<String> = Vec::new();
    {
        let mut written = vec![false; nbytes];
        for op in g.built.ops.iter() {
            let t = g.built.tensors[op.dst[0] as usize];
            opinfo.push(format!("code{} ty{} ne{:?}", op.opcode, t.ty, t.ne));
        }
        for (oi, op) in g.built.ops.iter().enumerate().rev() {
            for &d in op.dst.iter() {
                if d == 0xffff {
                    continue;
                }
                let t = g.built.tensors[d as usize];
                if g.built.bufs[t.buf as usize] != graph::BUF_C {
                    continue;
                }
                let (a, b) = (t.off as usize, ((t.off + graph::tensor_bytes(&t)) as usize).min(nbytes));
                let mut i = a;
                while i < b {
                    if written[i] {
                        i += 1;
                        continue;
                    }
                    let s0 = i;
                    while i < b && !written[i] {
                        i += 1;
                    }
                    spans.push((oi, s0, i));
                }
            }
            for &d in op.dst.iter() {
                if d == 0xffff {
                    continue;
                }
                let t = g.built.tensors[d as usize];
                if g.built.bufs[t.buf as usize] != graph::BUF_C {
                    continue;
                }
                let (a, b) = (t.off as usize, ((t.off + graph::tensor_bytes(&t)) as usize).min(nbytes));
                for x in &mut written[a..b] {
                    *x = true;
                }
            }
        }
    }
    println!("{} rows -> bucket {l}, {} ops", toks.len(), g.built.ops.len());
    let mut base_logits: Vec<f32> = Vec::new();
    let mut base_c: Vec<u8> = Vec::new();
    for r in 0..rounds {
        let logits = dev.prefill(&mut sess, &rows, &[]);
        let c = dev.c.as_slice()[..nbytes].to_vec();
        if dec {
            dev.decode(&mut sess, 151645, toks.len() as u32);
        }
        if r == 0 {
            println!("round 0: argmax {} ({:.3})", argmax(&logits), logits[argmax(&logits)]);
            base_logits = logits;
            base_c = c;
            continue;
        }
        let ld = logits.iter().zip(base_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let mut per_op: Vec<(usize, f32)> = Vec::new();
        for &(oi, a, b) in &spans {
            let mut d = 0f32;
            let mut i = a;
            while i + 4 <= b {
                let x = f32::from_le_bytes(c[i..i + 4].try_into().unwrap());
                let y = f32::from_le_bytes(base_c[i..i + 4].try_into().unwrap());
                if x.to_bits() != y.to_bits() {
                    d = d.max((x - y).abs());
                }
                i += 4;
            }
            if d > 0.0 {
                match per_op.last_mut() {
                    Some(last) if last.0 == oi => last.1 = last.1.max(d),
                    _ => per_op.push((oi, d)),
                }
            }
        }
        per_op.sort_by_key(|x| x.0);
        print!("round {r}: logits max abs {ld:.3e}, {} ops differ", per_op.len());
        for (oi, d) in per_op.iter().take(3) {
            print!(" | op{oi} {} dmax {d:.3e}", opinfo[*oi]);
        }
        println!();
    }
}

/// decode 门：prefill（文本 token）+ N 步 decode，逐步对拍 A 的 pd5 参考（prefill/decode 各一份 logits）。
fn cmd_s13_decode(llm: &str, tokens_path: &str, ref_pre: &str, ref_dec: &str, steps: usize) {
    let toks: Vec<i32> = read_file(tokens_path).chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    let m = toks.len();
    let mut sess = Session::open(SessionConfig { msg_size: 8 * 1024 * 1024 - 8192 }).expect("open session");
    let mut dev = LlmDev::new(&mut sess, llm);
    println!("{}", dev.info());
    let rows: Vec<Row> = toks.iter().map(|&t| Row::Tok(t)).collect();
    let t0 = std::time::Instant::now();
    let mut logits = dev.prefill(&mut sess, &rows, &[]);
    let pre_ms = t0.elapsed().as_secs_f64() * 1e3;
    let pre0 = logits.clone();
    let tok0 = argmax(&logits);
    println!("prefill {m} rows (bucket {}): {pre_ms:.1} ms, argmax {tok0} ({:.3})", LlmDev::bucket(m), logits[tok0]);
    let cmp_ref = |tag: &str, ours: &[f32], path: &str| {
        if path.is_empty() {
            return;
        }
        let rv: Vec<f32> = read_file(path).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut maxd = 0f32;
        let mut am = 0usize;
        for (i, (a, b)) in ours.iter().zip(rv.iter()).enumerate() {
            if (a - b).abs() > maxd {
                maxd = (a - b).abs();
                am = i;
            }
        }
        println!("  {tag} vs {}: max abs {:.3e} at {} (ours {:.4} ref {:.4}), argmax ours {} ref {}", path.rsplit('/').next().unwrap(), maxd, am, ours[am], rv[am], argmax(ours), argmax(&rv));
    };
    cmp_ref("prefill logits", &logits, ref_pre);
    let dump_dir = std::env::var("S13_DUMP").ok();
    let dump = |tag: &str, v: &[f32]| {
        if let Some(d) = &dump_dir {
            let _ = std::fs::create_dir_all(d);
            let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{d}/{tag}.bin"), b).unwrap();
        }
    };
    dump("prefill_logits", &logits);
    let mut tok = tok0 as i32;
    let mut dec0: Vec<f32> = Vec::new();
    for step in 0..steps {
        let t1 = std::time::Instant::now();
        logits = dev.decode(&mut sess, tok, (m + step) as u32);
        let ms = t1.elapsed().as_secs_f64() * 1e3;
        let nx = argmax(&logits);
        println!("decode step {step}: in {tok} pos {} {ms:.2} ms -> argmax {nx} ({:.3})", m + step, logits[nx]);
        dump(&format!("decode_logits{step}"), &logits);
        if step == 0 {
            cmp_ref("decode logits", &logits, ref_dec);
            dec0 = logits.clone();
        }
        tok = nx as i32;
    }
    // 重复请求（同 session/同 KV buffer）：第 2 轮 prefill / decode 应与第 1 轮逐位相同
    let rounds: usize = std::env::var("S13_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let maxd = |a: &[f32], b: &[f32]| a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    for r in 1..rounds {
        let t2 = std::time::Instant::now();
        let lg = dev.prefill(&mut sess, &rows, &[]);
        let pre_ms = t2.elapsed().as_secs_f64() * 1e3;
        let t3 = std::time::Instant::now();
        let dl = dev.decode(&mut sess, tok0 as i32, m as u32);
        let dec_ms = t3.elapsed().as_secs_f64() * 1e3;
        println!(
            "round {r}: prefill {:.1} ms (argmax {}) decode {:.1} ms (argmax {}) | vs round0 max abs pre {:.3e} dec {:.3e}",
            pre_ms, argmax(&lg), dec_ms, argmax(&dl), maxd(&lg, &pre0), maxd(&dl, &dec0)
        );
    }
}

/// verify 门：m 个候选 token 一次前向（verify 图）的 logits 应与逐个 decode 逐步一致
/// （贪心 verify 等价），并给出 verify vs decode 的时延对比。
/// 用法: s26-verify <llm.gguf> <tokens.bin> [m] [reps] [scan 块数]
fn cmd_s26_verify(llm: &str, tokens_path: &str, m: usize, reps: usize, scan: usize) {
    let toks: Vec<i32> = read_file(tokens_path).chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    let n = toks.len();
    let mut sess = Session::open(SessionConfig { msg_size: 8 * 1024 * 1024 - 8192 }).expect("open session");
    let mut dev = LlmDev::new(&mut sess, llm);
    println!("{}", dev.info());
    let rows: Vec<Row> = toks.iter().map(|&t| Row::Tok(t)).collect();

    // 1) 基线：prefill 后逐个 decode，记下 m 个贪心 token 与 m 组 logits
    let mut logits = dev.prefill(&mut sess, &rows, &[]);
    let mut cand: Vec<i32> = Vec::new();
    let mut base: Vec<Vec<f32>> = Vec::new();
    let mut dec_ms: Vec<f64> = Vec::new();
    for i in 0..m {
        let t = argmax(&logits) as i32;
        cand.push(t);
        let t0 = std::time::Instant::now();
        logits = dev.decode(&mut sess, t, (n + i) as u32);
        dec_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        base.push(logits.clone());
    }
    println!(
        "decode: {} 步 avg {:.2} ms（min {:.2} max {:.2}）| 候选 token {:?}",
        m,
        dec_ms.iter().sum::<f64>() / m as f64,
        dec_ms.iter().cloned().fold(f64::MAX, f64::min),
        dec_ms.iter().cloned().fold(0.0, f64::max),
        cand
    );

    // 2) KV 复位（同 prefill 再跑一次）→ verify 一次出 m 组 logits
    dev.prefill(&mut sess, &rows, &[]);
    let t0 = std::time::Instant::now();
    let vl = dev.verify(&mut sess, &cand, n as u32);
    let v0 = t0.elapsed().as_secs_f64() * 1e3;
    let mut agree = 0;
    for i in 0..m {
        let (a, b) = (&vl[i], &base[i]);
        let mut maxd = 0f32;
        for (x, y) in a.iter().zip(b.iter()) {
            maxd = maxd.max((x - y).abs());
        }
        let (aa, ab) = (argmax(a), argmax(b));
        // top-2 间隔（看近 tie 有多近）
        let mut s = a.to_vec();
        s.sort_by(|x, y| y.partial_cmp(x).unwrap());
        let gap = s[0] - s[1];
        if aa == ab {
            agree += 1;
        }
        println!(
            "  row {i}: verify argmax {aa} ({:.3}) | decode argmax {ab} ({:.3}) | max abs {maxd:.3e} | top2 gap {gap:.3}",
            a[aa], b[ab]
        );
    }
    println!("verify m={m} pos={n}: {v0:.2} ms（首次，含惰性建图）| argmax 一致 {agree}/{m}");

    // 3) 时延：reps 次 verify（每次重写同一批 KV 行，状态不变）
    let mut ms: Vec<f64> = Vec::new();
    for _ in 0..reps {
        let t0 = std::time::Instant::now();
        let _ = dev.verify(&mut sess, &cand, n as u32);
        ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let avg = ms.iter().sum::<f64>() / ms.len() as f64;
    println!(
        "verify m={m}: {reps} 次 avg {avg:.2} ms（min {:.2} max {:.2}）",
        ms.iter().cloned().fold(f64::MAX, f64::min),
        ms.iter().cloned().fold(0.0, f64::max)
    );

    // 4) scan：走 N 块（每块 m 个 token），统计 verify 与 decode 链的 argmax 分歧（近 tie 翻字率）
    if scan > 0 {
        let mm = graph::LLM_VERIFY_M as usize;
        let mut lg = dev.prefill(&mut sess, &rows, &[]);
        let mut ref_toks: Vec<i32> = Vec::new();
        let mut ref_am: Vec<usize> = Vec::new();
        let mut ref_gap: Vec<f32> = Vec::new();
        for i in 0..scan * mm {
            let t = argmax(&lg);
            ref_toks.push(t as i32);
            lg = dev.decode(&mut sess, t as i32, (n + i) as u32);
            let a = argmax(&lg);
            ref_am.push(a);
            let mut s2 = lg.clone();
            s2.sort_by(|x, y| y.partial_cmp(x).unwrap());
            ref_gap.push(s2[0] - s2[1]);
        }
        dev.prefill(&mut sess, &rows, &[]);
        let (mut bad, mut minbad_gap, mut minbad_at) = (0usize, f32::MAX, 0usize);
        for b in 0..scan {
            let toks = &ref_toks[b * mm..(b + 1) * mm];
            let vl = dev.verify(&mut sess, toks, (n + b * mm) as u32);
            for i in 0..mm {
                let a = argmax(&vl[i]);
                if a != ref_am[b * mm + i] {
                    bad += 1;
                    if ref_gap[b * mm + i] < minbad_gap {
                        minbad_gap = ref_gap[b * mm + i];
                        minbad_at = b * mm + i;
                    }
                }
            }
        }
        let tot = scan * mm;
        println!(
            "scan {scan} 块 / {tot} token：verify 与 decode 链 argmax 分歧 {bad} 处（{:.2}%）| 分歧处最小 top2 gap {:.3}（token #{minbad_at}）",
            100.0 * bad as f64 / tot as f64,
            if bad > 0 { minbad_gap } else { 0.0 }
        );
        let mut g2 = ref_gap.clone();
        g2.sort_by(|x, y| x.partial_cmp(y).unwrap());
        println!(
            "decode 链 top2 gap：min {:.3} / p10 {:.3} / 中位 {:.3}（gap<0.5 的 token {} 个）",
            g2[0],
            g2[g2.len() / 10],
            g2[g2.len() / 2],
            ref_gap.iter().filter(|&&x| x < 0.5).count()
        );
    }
}

/// draft 门：dflash2 draft 图（inject + main）的数值与时延（`tools/draftref.py` 对拍）。
/// 用法: s26-draft <llm.gguf> <draft.gguf> <tokens.bin> [reps] [outdir]
fn cmd_s26_draft(llm: &str, draft: &str, tokens_path: &str, reps: usize, outdir: Option<&str>) {
    let toks: Vec<i32> = read_file(tokens_path).chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    let n = toks.len();
    let mut sess = Session::open(SessionConfig { msg_size: 8 * 1024 * 1024 - 8192 }).expect("open session");
    let mut dev = LlmDev::new(&mut sess, llm);
    let mut dr = DraftDev::new(&mut sess, draft, llm, &dev.w);
    println!("{}", dev.info());
    println!("{}", dr.info());
    dev.no_prefix = true;
    let rows: Vec<Row> = toks.iter().map(|&t| Row::Tok(t)).collect();
    let noprefill = std::env::var("QAS_SKIP_PREFILL").is_ok();
    let mut logits = vec![0f32; graph::LLM_VOCAB as usize];
    if !noprefill {
        logits = dev.prefill(&mut sess, &rows, &[]);
    }
    let taps = if noprefill { vec![vec![0f32; n * 2048]; 3] } else { dev.taps(n as u32) };
    let skipinj = std::env::var("QAS_SKIP_INJECT").is_ok();
    if !skipinj {
        let t0 = std::time::Instant::now();
        dr.inject(&mut sess, &taps, n, 0);
        println!("inject {n} 行（{:.0} ms）", t0.elapsed().as_secs_f64() * 1e3);
    }

    let anchor = argmax(&logits) as i32;
    let mut btoks = vec![151705i32; graph::D_BLK as usize];
    btoks[0] = anchor;
    let t0 = std::time::Instant::now();
    let (dl, gate) = dr.block(&mut sess, &btoks, n as u32);
    println!("block（首次，含惰性）：{:.2} ms | anchor {anchor}", t0.elapsed().as_secs_f64() * 1e3);
    for (i, row) in dl.iter().enumerate() {
        let a = argmax(row);
        println!("  row {i} (pos {}): argmax {a} ({:.3}) | |logits|max {:.2}", n + i, row[a], row.iter().fold(0f32, |x, &y| x.max(y.abs())));
    }
    let sel = dr.selector_walk(&dl.iter().map(|r| qwen3_asr::llm::top_k(r, qwen3_asr::llm::SEL_K)).collect::<Vec<_>>(), &gate, anchor);
    println!("selector walk: {:?}", sel);
    if std::env::var("QAS_DRAFT_DBG").is_ok() {
        let d = outdir.unwrap_or("/tmp");
        for i in 0..graph::D_DBG_SLOTS {
            let lo = (graph::D_IO_DBG + i as u64 * graph::D_DBG_SLOT) as usize;
            std::fs::write(format!("{d}/dbg{i:02}.bin"), &dr.io.as_slice()[lo..lo + graph::D_DBG_SLOT as usize]).unwrap();
        }
    }
    if let Some(d) = outdir {
        for (k, t) in taps.iter().enumerate() {
            let il = graph::LLM_TAP_LAYERS[k];
            let b: Vec<u8> = t.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{d}/draft_tap{il}.bin"), b).unwrap();
        }
        let mut b: Vec<u8> = Vec::new();
        for row in &dl {
            for x in row {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        std::fs::write(format!("{d}/draft_logits.bin"), &b).unwrap();
        std::fs::write(format!("{d}/draft_tokens.txt"), format!("{n} {anchor}\n")).unwrap();
        std::fs::write(format!("{d}/draft_block_toks.bin"), btoks.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
    // 时延 + 确定性（同样输入再跑一次逐字节比）
    let mut avg = 0f64;
    for _ in 0..reps {
        let t0 = std::time::Instant::now();
        let _ = dr.block(&mut sess, &btoks, n as u32);
        avg += t0.elapsed().as_secs_f64() * 1e3;
    }
    let (dl2, _gate2) = dr.block(&mut sess, &btoks, n as u32);
    let mut diff = 0f32;
    for i in 0..dl.len() {
        for j in 0..dl[i].len() {
            diff = diff.max((dl[i][j] - dl2[i][j]).abs());
        }
    }
    println!("block: {reps} 次 avg {:.2} ms | 重复性 max abs {diff:.3e}", avg / reps as f64);
    if !skipinj {
        let t0 = std::time::Instant::now();
        dr.inject(&mut sess, &taps, n, 0);
        println!("inject {n} 行: {:.2} ms（二次）", t0.elapsed().as_secs_f64() * 1e3);
    }
}

/// tap 门：target 图在层输入 2/14/25 处把 hidden 拷进 IO 的 tap 区（= dflash2 draft 的 inject 输入）。
/// prefill 后 dump 3 路 tap（`llmref.py --taps` 对拍）；verify 的 tap 与逐个 decode 的 tap 逐行对照。
/// 用法: s26-tap <llm.gguf> <tokens.bin> [outdir]
fn cmd_s26_tap(llm: &str, tokens_path: &str, outdir: Option<&str>) {
    let toks: Vec<i32> = read_file(tokens_path).chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    let n = toks.len();
    let mut sess = Session::open(SessionConfig { msg_size: 8 * 1024 * 1024 - 8192 }).expect("open session");
    let mut dev = LlmDev::new(&mut sess, llm);
    println!("{}", dev.info());
    let rows: Vec<Row> = toks.iter().map(|&t| Row::Tok(t)).collect();
    let rowlen = graph::LLM_EMBD as usize;

    // 1) prefill → 3 路 tap（n 行）
    let t0 = std::time::Instant::now();
    let mut lg = dev.prefill(&mut sess, &rows, &[]);
    let pre_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("prefill {n} 行（bucket {}）{pre_ms:.1} ms", LlmDev::bucket(n));
    let tp = dev.taps(n as u32);
    for (k, t) in tp.iter().enumerate() {
        let il = graph::LLM_TAP_LAYERS[k];
        let mx = t.iter().fold(0f32, |a, &x| a.max(x.abs()));
        let mut norms: Vec<f32> = t.chunks_exact(rowlen).map(|r| r.iter().map(|x| x * x).sum::<f32>().sqrt()).collect();
        norms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "tap{k} (层 {il} 输入): {n} 行 |x|max {mx:.3} | 行 L2 min {:.2} 中位 {:.2} max {:.2}",
            norms[0],
            norms[norms.len() / 2],
            norms[norms.len() - 1]
        );
        if let Some(d) = outdir {
            let b: Vec<u8> = t.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{d}/tap{il}.bin"), b).unwrap();
        }
    }

    // 2) 逐个 decode m 步（每步读 1 行 tap）→ prefill 复位 → verify 一次 8 行 → 逐行对照
    let m = graph::LLM_VERIFY_M as usize;
    let mut cand: Vec<i32> = Vec::new();
    let mut dtap: Vec<Vec<f32>> = vec![Vec::new(); tp.len()];
    for i in 0..m {
        let t = argmax(&lg) as i32;
        cand.push(t);
        lg = dev.decode(&mut sess, t, (n + i) as u32);
        let d = dev.taps(1);
        for k in 0..d.len() {
            dtap[k].extend_from_slice(&d[k]);
        }
    }
    dev.prefill(&mut sess, &rows, &[]);
    dev.verify(&mut sess, &cand, n as u32);
    let vt = dev.taps(m as u32);
    for k in 0..vt.len() {
        let (mut mx, mut mxr) = (0f32, 0f32);
        for (a, b) in vt[k].iter().zip(dtap[k].iter()) {
            mx = mx.max((a - b).abs());
            mxr = mxr.max(b.abs());
        }
        println!(
            "tap{k} (层 {}) verify {m} 行 vs 逐个 decode：max abs {mx:.3e}（|decode|max {mxr:.2}，相对 {:.2}%）",
            graph::LLM_TAP_LAYERS[k],
            100.0 * mx / mxr
        );
    }
    if let Some(d) = outdir {
        for (k, t) in vt.iter().enumerate() {
            let il = graph::LLM_TAP_LAYERS[k];
            let b: Vec<u8> = t.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{d}/tapv{il}.bin"), b).unwrap();
        }
    }
    let t1 = std::time::Instant::now();
    for _ in 0..10 {
        dev.verify(&mut sess, &cand, n as u32);
    }
    println!("verify m={m}（含 3 路 tap）：10 次 avg {:.2} ms", t1.elapsed().as_secs_f64() * 1e3 / 10.0);
}

/// 重建 kparams 表（host 跑，不碰设备）：把当前全部图（encoder + prefill 13 桶 + decode 3 档）的
/// 缺的表项由 `kpsolve`（htp-kparams.cpp 的 Rust 移植）进程内求解后合并。
/// `--all` 重解全部条目并与冻结表比对。输出按 hash 升序、只留图里用到的项。

/// 把 Desc 转成 kpsolve 的张量视图；`extra` 标志位即 skel 的 tensor flags。
fn kp_tensor(d: &qwen3_asr::graph::Desc) -> qwen3_asr::kpsolve::T {
    qwen3_asr::kpsolve::T {
        ty: d.ty,
        flags: d.flags,
        ne: [d.ne[0] as i64, d.ne[1] as i64, d.ne[2] as i64, d.ne[3] as i64],
        nb: [d.nb[0] as i64, d.nb[1] as i64, d.nb[2] as i64, d.nb[3] as i64],
    }
}

/// 单个 op 的内核参数求解。
fn solve_op(
    opcode: u32,
    params: &[i32; HTP_OP_MAX_PARAMS],
    src: &[qwen3_asr::graph::Desc],
    dst: &[qwen3_asr::graph::Desc],
) -> Option<[i32; HTP_OP_MAX_KERN_PARAMS]> {
    use qwen3_asr::kpsolve::{Op, T};
    let ts: Vec<T> = src.iter().map(kp_tensor).collect();
    let ds: Vec<T> = dst.iter().map(kp_tensor).collect();
    if ts.is_empty() || ds.is_empty() {
        return None;
    }
    let op = Op { opcode, params: *params, src: ts.iter().collect(), dst: &ds[0], outputs: ds.iter().collect() };
    qwen3_asr::kpsolve::solve(&op, preseed(opcode, src, dst))
}

/// 与冻结表逐字节比对（`--all` 时表里已有同 hash 的答案）。
fn check_against_table(
    table: &std::collections::BTreeMap<u64, [i32; HTP_OP_MAX_KERN_PARAMS]>,
    h: u64,
    opcode: u32,
    v: &[i32; HTP_OP_MAX_KERN_PARAMS],
) {
    if let Some(old) = table.get(&h) {
        if old != v {
            qwen3_asr::eerr!("求解结果与表不一致: hash {h:016x} opcode {opcode}");
            std::process::exit(1);
        }
    }
}

/// mm 族的融合元数据（norm 权重下标 / glu op / eps）：照 llama.cpp `infer_preseed` 的约定由输入布局反推。
fn preseed(opcode: u32, src: &[qwen3_asr::graph::Desc], dst: &[qwen3_asr::graph::Desc]) -> qwen3_asr::kpsolve::Preseed {
    use qwen3_asr::kpsolve::Preseed;
    let mut p = Preseed::default();
    let base = match opcode {
        HTP_OP_MUL_MAT => 2,
        HTP_OP_MUL_MAT_ADD => 3,
        HTP_OP_MUL_MAT_NX => dst.len() + 1,
        HTP_OP_MUL_MAT_NX_GLU => 3,
        _ => return p,
    };
    if opcode == HTP_OP_MUL_MAT_NX_GLU {
        p.glu_op = HTP_OP_GLU_SWIGLU as u8;
    }
    if src.len() > base {
        p.norm_w_idx = base as u8;
        p.norm_eps = 1e-6;
    }
    if src.len() > base + 1 {
        p.norm_glu_op = HTP_OP_GLU_SWIGLU as u8;
    }
    p
}

fn cmd_kp_gen(llm: &str, mmproj: &str, out: &str, all: bool) {
    use qwen3_asr::graph::Desc;
    use qwen3_asr::kparams::{KpTable, key_hash, key_tensor, write_table};
    use std::collections::BTreeMap;

    let kp = KpTable::new();
    let mut ws = graph::WeightSet::new();
    ws.add_gguf(llm);
    ws.add_gguf(mmproj);
    let mut graphs: Vec<graph::Built> = vec![graph::build_encoder(&ws, &kp).built];
    // prefill 桶（整算） + 前缀缓存用的 (桶宽 M, KV 视图宽度 n_kv) 组合
    for l in (qwen3_asr::llm::PREFILL_MIN_L..=graph::LLM_MAX_L).step_by(32) {
        graphs.push(graph::build_prefill(&ws, &kp, l).built);
        for n_kv in [256u32, 512, 1024] {
            if n_kv >= l {
                graphs.push(graph::build_prefill_shape(&ws, &kp, l, n_kv).built);
            }
        }
    }
    for n_kv in qwen3_asr::llm::DEC_NKV {
        graphs.push(graph::build_decode(&ws, &kp, n_kv).built);
    }
    // verify 图（固定 LLM_VERIFY_M 行一次出 m 组 logits）
    for n_kv in qwen3_asr::llm::DEC_NKV {
        graphs.push(graph::build_verify(&ws, &kp, graph::LLM_VERIFY_M, n_kv).built);
    }
    // dflash2 draft 图（inject + main 3 档）；draft gguf 由 DRAFT_GGUF 给
    if let Ok(draft) = std::env::var("DRAFT_GGUF") {
        let mut dws = graph::WeightSet::new();
        qwen3_asr::llm::add_draft_weights(&mut dws, &draft);
        let mut hws = graph::WeightSet::new();
        hws.add_one(llm, "output.weight");
        for m in [graph::D_INJ_M8, graph::D_INJ_M] {
            graphs.push(graph::build_draft_inject(&dws, &kp, m).built);
        }
        for n_kv in qwen3_asr::llm::DEC_NKV {
            graphs.push(graph::build_draft_main(&dws, &hws, &kp, n_kv).built);
        }
    }

    // 全图 op → hash → 描述符（同 hash 出现多次只留一份；nb 不同要报出来，hash 不含步长）
    let mut reqs: BTreeMap<u64, (u32, [i32; HTP_OP_MAX_PARAMS], Vec<Desc>, Vec<Desc>)> = BTreeMap::new();
    let mut dup_nb = 0;
    let mut n_ops = 0;
    for built in &graphs {
        // kpgen 拿到的是 llama.cpp 的 ggml 张量：tiled 权重的步长是**连续**步长
        // （nb[1] = ggml_row_size），tile 步长只活在设备描述符里。hash 不含 nb，故无影响。
        let d = |i: u16| {
            let t = built.tensors[i as usize];
            if t.flags & HTP_TENSOR_TILED != 0 {
                let nb0 = type_block(t.ty).1 as u32;
                let nb1 = row_size(t.ty, t.ne[0] as u64) as u32;
                let nb2 = nb1 * t.ne[1];
                let nb3 = nb2 * t.ne[2];
                Desc { ty: t.ty, flags: t.flags, ne: t.ne, nb: [nb0, nb1, nb2, nb3] }
            } else {
                Desc { ty: t.ty, flags: t.flags, ne: t.ne, nb: t.nb }
            }
        };
        for o in &built.ops {
            n_ops += 1;
            let src: Vec<Desc> = o.src.iter().filter(|&&s| s != 0xffff).map(|&s| d(s)).collect();
            let dst: Vec<Desc> = o.dst.iter().filter(|&&s| s != 0xffff).map(|&s| d(s)).collect();
            let kt = |v: &[Desc]| -> Vec<[u32; 6]> {
                v.iter().map(|x| key_tensor(x.ty, x.flags, x.ne)).collect()
            };
            let h = key_hash(o.opcode, &o.params, &kt(&src), &kt(&dst));
            // GET_ROWS 的 key 忽略表高（见 kparams.rs）：比对时先把 src0 的行数/步长抹平
            let flat = |v: &Vec<Desc>| -> Vec<Desc> {
                let mut v = v.clone();
                if o.opcode == HTP_OP_GET_ROWS {
                    v[0].ne[1..].fill(0);
                    v[0].nb[1..].fill(0);
                }
                v
            };
            match reqs.get(&h) {
                Some((_, _, s0, d0)) => {
                    if flat(s0) != flat(&src) || *d0 != dst {
                        dup_nb += 1;
                    }
                }
                None => {
                    reqs.insert(h, (o.opcode, o.params, src, dst));
                }
            }
        }
    }
    if dup_nb > 0 {
        qwen3_asr::eerr!("warning: {dup_nb} 个 op 与同 hash 条目描述符不同（步长不在 hash 里）");
    }

    let table: BTreeMap<u64, [i32; HTP_OP_MAX_KERN_PARAMS]> = kp.entries().collect();
    let missing: Vec<u64> = reqs.keys().copied().filter(|h| !table.contains_key(h)).collect();
    let unused = table.keys().filter(|h| !reqs.contains_key(h)).count();
    println!(
        "{n_ops} ops / {} 个 hash（{} 图）· 表 {} 条 · 缺 {} · 表中不用 {}",
        reqs.len(),
        graphs.len(),
        table.len(),
        missing.len(),
        unused
    );
    let ask: Vec<u64> = if all { reqs.keys().copied().collect() } else { missing };
    if ask.is_empty() {
        println!("表已覆盖全部 op（--all 可重解校验）");
        return;
    }

    let mut solved: BTreeMap<u64, [i32; HTP_OP_MAX_KERN_PARAMS]> = BTreeMap::new();
    let mut unsolved: Vec<u64> = Vec::new();
    for h in &ask {
        let (opcode, params, src, dst) = &reqs[h];
        match solve_op(*opcode, params, src, dst) {
            Some(v) => {
                check_against_table(&table, *h, *opcode, &v);
                solved.insert(*h, v);
            }
            None => unsolved.push(*h),
        }
    }
    if !unsolved.is_empty() {
        let missing_ops: std::collections::BTreeSet<u32> = unsolved.iter().map(|h| reqs[h].0).collect();
        qwen3_asr::eerr!(
            "kpsolve: {} / {} 条解不出来（opcode {:?}），先补 src/kpsolve.rs 对应求解器",
            unsolved.len(),
            ask.len(),
            missing_ops
        );
        std::process::exit(1);
    }

    let merged: Vec<(u64, [i32; HTP_OP_MAX_KERN_PARAMS])> = reqs
        .keys()
        .map(|h| (*h, *solved.get(h).or_else(|| table.get(h)).unwrap_or_else(|| panic!("hash {h:016x} 未求解"))))
        .collect();
    write_table(out, &merged);
    println!("写 {out}: {} 条（解 {} 条，丢 {} 条不在图里）", merged.len(), ask.len(), unused);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("probe") => cmd_probe(),
        Some("s11-tile") => {
            if args.len() < 5 {
                qwen3_asr::eerr!("usage: qwen3-asr s11-tile <gguf> <tensor> <out.bin>");
                std::process::exit(1);
            }
            cmd_s11_tile(&args[2], &args[3], &args[4]);
        }
        Some("s11-sha") => {
            if args.len() < 3 {
                qwen3_asr::eerr!("usage: qwen3-asr s11-sha <gguf> [out.txt]");
                std::process::exit(1);
            }
            cmd_s11_sha(&args[2], args.get(3).map(|s| s.as_str()));
        }
        Some("s13-ops") => {
            if args.len() < 4 {
                qwen3_asr::eerr!("usage: qwen3-asr s13-ops <llm.gguf|mmproj.gguf> <enc|prefill:L|decode> <out.txt>");
                std::process::exit(1);
            }
            let (kind, l) = match args[3].split_once(':') {
                Some((k, v)) => (k, v.parse().unwrap()),
                None => (args[3].as_str(), 0),
            };
            cmd_s13_ops(&args[2], kind, l, &args[4]);
        }
        Some("s16-diff") => {
            if args.len() < 4 {
                qwen3_asr::eerr!("usage: qwen3-asr s16-diff <llm.gguf> <tokens.bin> [rounds] [dec]");
                std::process::exit(1);
            }
            let rounds = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(3);
            let dec = args.get(5).map(|s| s == "dec").unwrap_or(true);
            cmd_s16_diff(&args[2], &args[3], rounds, dec);
        }
        Some("s13-decode") => {
            if args.len() < 6 {
                qwen3_asr::eerr!("usage: qwen3-asr s13-decode <llm.gguf> <tokens.bin> <ref_prefill_logits.bin|-> <ref_decode_logits.bin|-> [steps]");
                std::process::exit(1);
            }
            let steps = args.get(6).map(|s| s.parse().unwrap()).unwrap_or(1);
            let norm = |s: &String| if s == "-" { String::new() } else { s.clone() };
            cmd_s13_decode(&args[2], &args[3], &norm(&args[4]), &norm(&args[5]), steps);
        }
        Some("s26-verify") => {
            if args.len() < 4 {
                qwen3_asr::eerr!("usage: qwen3-asr s26-verify <llm.gguf> <tokens.bin> [m] [reps] [scan 块数]");
                std::process::exit(1);
            }
            let m = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(graph::LLM_VERIFY_M as usize);
            let reps = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(20);
            let scan = args.get(6).map(|s| s.parse().unwrap()).unwrap_or(0);
            cmd_s26_verify(&args[2], &args[3], m, reps, scan);
        }
        Some("s26-tap") => {
            if args.len() < 4 {
                qwen3_asr::eerr!("usage: qwen3-asr s26-tap <llm.gguf> <tokens.bin> [outdir]");
                std::process::exit(1);
            }
            cmd_s26_tap(&args[2], &args[3], args.get(4).map(|s| s.as_str()));
        }
        Some("s26-draft") => {
            if args.len() < 5 {
                qwen3_asr::eerr!("usage: qwen3-asr s26-draft <llm.gguf> <draft.gguf> <tokens.bin> [reps] [outdir]");
                std::process::exit(1);
            }
            let reps = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(10);
            cmd_s26_draft(&args[2], &args[3], &args[4], reps, args.get(6).map(|s| s.as_str()));
        }
        Some("s12-mel") => {
            if args.len() < 4 {
                qwen3_asr::eerr!("usage: qwen3-asr s12-mel <wav> <mel_ref.bin>");
                std::process::exit(1);
            }
            cmd_s12_mel(&args[2], &args[3]);
        }
        Some("s12-enc") => {
            if args.len() < 6 {
                qwen3_asr::eerr!("usage: qwen3-asr s12-enc <mmproj.gguf> <wav|mel.bin> <ref_projected.bin> <out.bin>");
                std::process::exit(1);
            }
            cmd_s12_enc(&args[2], &args[3], &args[4], &args[5]);
        }
        Some("run") => cmd_run(&args[2..]),
        Some("tok") => cmd_tok(&args[2..]),
        Some("serve") => cmd_serve(&args[2..]),
        Some("kp-gen") => {
            let mut pos: Vec<&String> = Vec::new();
            let mut all = false;
            for a in &args[2..] {
                if a == "--all" {
                    all = true;
                } else {
                    pos.push(a);
                }
            }
            if pos.len() < 2 {
                qwen3_asr::eerr!("usage: qwen3-asr kp-gen <llm.gguf> <mmproj.gguf> [out.bin] [--all]");
                std::process::exit(1);
            }
            let out = match pos.get(2) {
                Some(s) => s.as_str(),
                None if all => {
                    qwen3_asr::eerr!("--all 只做校验，请显式给 out（例如 /tmp/kp.out）");
                    std::process::exit(1);
                }
                None => "src/kparams.bin",
            };
            cmd_kp_gen(pos[0], pos[1], out, all);
        }
        Some("s10") => {
            if args.len() < 6 {
                qwen3_asr::eerr!("usage: qwen3-asr s10 <dump.bin> <weight.tiled.bin> <act.bin> <out.bin>");
                std::process::exit(1);
            }
            cmd_s10(&args[2], &args[3], &args[4], &args[5]);
        }
        _ => {
            qwen3_asr::eerr!("usage: qwen3-asr run <llm> <mmproj> <wav>... | serve <llm> <mmproj> [--port N] | kp-gen <llm> <mmproj> [out.bin] [--all] | probe | s12-mel | s12-enc | s13-ops | s13-decode | s16-diff | s26-verify | s26-tap | s11-sha | s11-tile | s10");
            std::process::exit(1);
        }
    }
}
