#!/usr/bin/env python3
"""numpy 参考实现：dflash2 draft（inject + 8 行 block），与 HTP draft 图对拍。

用法: draftref.py <draft.gguf> <target_llm.gguf> <tapdir> <n_rows> [--block-beg POS]

tapdir 里要有 device dump 的 draft_tap{2,14,25}.bin（每路 [n_rows, 2048] f32 行主序）
与 draft_block_toks.bin（8 个 i32 block token）。位置约定：prompt 行 0..n-1，block 行 n..n+7。

语义照 llama.cpp `dflash2.cpp` / `dflash.cpp`：
  inject: 3 路 tap [rows, 2048] 按行拼 [6144] → fc → RMSNorm(enc.output_norm, 1e-6) → per layer
          K = wk@inp_g → per-head RMSNorm(attn_k_norm) → RoPE（NeoX, theta 1e6）；V = wv@inp_g（无 norm）→ draft KV[pos]
  block:  inpL = target.token_embd[token]；每层 attn_norm → attn_conv_proj → conv(side0) → q/k/v → q_norm/k_norm
          → RoPE(pos) → 写 draft KV → 块内非因果 FA（GQA 16/8，scale 1/sqrt(128)）→ wo → conv(side1)
          → ffn_norm → ffn_conv_proj → conv(side0) → swiglu(gate,up) → down → conv(side1) → 残差
          尾: RMSNorm(output_norm) → 共享 target head（output.weight）
  conv: out[c,r] = w0*x[c,r] + w1*x[c,r-1]（块内左 pad 0），w_tap = base[c,tap,side] + coeff[g,tap,side,r]，
        g = c//16，dyn 行 index = g + 128*(tap + 2*side)。
"""
import os
import sys
import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ggufref import GGUF

EPS = 1e-6
HID, FFN, NQ, NKV, DK = 2048, 6144, 16, 8, 128
N_LAYERS, VOCAB = 5, 151936
THETA = 1e6
BLK = 8
MASK_ID = 151705


def rmsnorm(x, w, eps=EPS):
    r = np.sqrt((x.astype(np.float32) ** 2).mean(axis=-1, keepdims=True) + eps)
    return ((x / r) * w).astype(np.float32)


def rope(x, pos):
    """x: [rows, heads, DK]；pos: [rows]；NeoX 旋转（j, j+64）。"""
    half = DK // 2
    theta_scale = THETA ** (-2.0 / DK)
    j = np.arange(half, dtype=np.float32)
    ang = (pos.astype(np.float32)[:, None] * (theta_scale ** j)[None, :]).astype(np.float32)
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    a, b = x[..., :half], x[..., half:]
    out = np.empty_like(x)
    out[..., :half] = a * c - b * s
    out[..., half:] = a * s + b * c
    return out


def load_f32_ggml(g, path, name, ne):
    """gguf 里 f32 张量按 ggml 顺序（ne0 最快）读成 numpy 形状 tuple(reversed(ne))。"""
    t = g.tensors[name]
    g.f.seek(g.data_off + t['off'])
    n = int(np.prod(ne))
    return np.frombuffer(g.f.read(n * 4), dtype=np.float32).reshape(tuple(reversed(ne)))


def conv2(x, dyn, base, side):
    """x: [rows, 2048]；dyn: [rows, 512]；base: [2(side), 2(tap), 2048]。"""
    rows, c = x.shape
    xp = np.zeros((rows, c), dtype=np.float32)
    xp[1:] = x[:-1]
    out = np.zeros((rows, c), dtype=np.float32)
    for tap in (0, 1):
        coff = dyn[:, 128 * (tap + 2 * side):][:, :128]  # [rows, 128 groups]
        w = base[side, tap][None, :] + np.repeat(coff, 16, axis=1)  # 通道 c 属于组 c//16
        out += w * (x if tap == 0 else xp)
    return out


def main():
    draft = sys.argv[1]
    target = sys.argv[2]
    tapdir = sys.argv[3]
    n_rows = int(sys.argv[4])
    gd = GGUF(draft)
    gt = GGUF(target)
    W = lambda n: gd.dequant(n).astype(np.float32)
    emb_t = gt.dequant('token_embd.weight').astype(np.float32)  # [2048, 151936]
    outw = gt.dequant('output.weight').astype(np.float32)  # [2048, 151936]

    # ---- inject
    taps = [np.fromfile(f'{tapdir}/draft_tap{il}.bin', dtype=np.float32).reshape(n_rows, HID) for il in (2, 14, 25)]
    inp = np.concatenate(taps, axis=1)  # [rows, 6144]
    g = inp @ W('fc.weight')  # [rows, 2048]
    g = rmsnorm(g, W('enc.output_norm.weight'))
    kv_k, kv_v = [], []
    pos_inj = np.arange(n_rows, dtype=np.float32)
    kvlen = n_rows + BLK
    for il in range(N_LAYERS):
        k = g @ W(f'blk.{il}.attn_k.weight')  # [rows, 1024]
        k = k.reshape(n_rows, NKV, DK)
        k = rmsnorm(k, W(f'blk.{il}.attn_k_norm.weight'))
        k = rope(k, pos_inj)
        v = g @ W(f'blk.{il}.attn_v.weight')
        kv_k.append(np.zeros((kvlen, NKV, DK), dtype=np.float32))
        kv_v.append(np.zeros((kvlen, NKV, DK), dtype=np.float32))
        kv_k[il][:n_rows] = k
        kv_v[il][:n_rows] = v.reshape(n_rows, NKV, DK)

    # ---- block
    btoks = np.fromfile(f'{tapdir}/draft_block_toks.bin', dtype=np.int32)
    assert len(btoks) == BLK
    inpL = emb_t[:, btoks].T.copy()  # [8, 2048]
    pos_blk = n_rows + np.arange(BLK, dtype=np.float32)
    for il in range(N_LAYERS):
        x = rmsnorm(inpL, W(f'blk.{il}.attn_norm.weight'))
        dyn = x @ W(f'blk.{il}.attn_conv_proj.weight')
        base_a = load_f32_ggml(gd, draft, f'blk.{il}.attn_conv_base', (HID, 2, 2))
        x = conv2(x, dyn, base_a, 0)
        q = (x @ W(f'blk.{il}.attn_q.weight')).reshape(BLK, NQ, DK)
        q = rmsnorm(q, W(f'blk.{il}.attn_q_norm.weight'))
        q = rope(q, pos_blk)
        k = (x @ W(f'blk.{il}.attn_k.weight')).reshape(BLK, NKV, DK)
        k = rmsnorm(k, W(f'blk.{il}.attn_k_norm.weight'))
        k = rope(k, pos_blk)
        v = (x @ W(f'blk.{il}.attn_v.weight')).reshape(BLK, NKV, DK)
        kv_k[il][n_rows:] = k
        kv_v[il][n_rows:] = v
        # attention: 每 head 看全部 kvlen 位置
        ao = np.zeros((BLK, NQ, DK), dtype=np.float32)
        for h in range(NQ):
            kh = kv_k[il][:, h // 2, :]  # [kvlen, DK]
            vh = kv_v[il][:, h // 2, :]
            sc = (q[:, h, :] @ kh.T) / np.sqrt(DK)  # [BLK, kvlen]
            sc -= sc.max(axis=-1, keepdims=True)
            p = np.exp(sc)
            p /= p.sum(axis=-1, keepdims=True)
            ao[:, h, :] = p @ vh
        o = ao.reshape(BLK, HID) @ W(f'blk.{il}.attn_output.weight')
        o = conv2(o, dyn, base_a, 1)
        ffn_inp = o + inpL
        y = rmsnorm(ffn_inp, W(f'blk.{il}.ffn_norm.weight'))
        dyn2 = y @ W(f'blk.{il}.ffn_conv_proj.weight')
        base_f = load_f32_ggml(gd, draft, f'blk.{il}.ffn_conv_base', (HID, 2, 2))
        y = conv2(y, dyn2, base_f, 0)
        gate = y @ W(f'blk.{il}.ffn_gate.weight')
        up = y @ W(f'blk.{il}.ffn_up.weight')
        sw = (gate / (1.0 + np.exp(-gate))) * up
        dn = sw @ W(f'blk.{il}.ffn_down.weight')
        dn = conv2(dn, dyn2, base_f, 1)
        inpL = dn + ffn_inp
    out = rmsnorm(inpL, W('output_norm.weight'))
    logits = out @ outw  # [8, 151936]
    ref_path = f'{tapdir}/draft_logits.bin'
    if os.path.exists(ref_path):
        dev = np.fromfile(ref_path, dtype=np.float32).reshape(BLK, VOCAB)
        for i in range(BLK):
            d = np.abs(dev[i] - logits[i])
            mx, at = d.max(), d.argmax()
            rm = np.sqrt((dev[i].astype(np.float64) ** 2).mean())
            print(f'row {i}: |dev|rms {rm:.3f} | max abs {mx:.4f} @ {at} | dev {dev[i][at]:.4f} ref {logits[i][at]:.4f} | argmax {dev[i].argmax()} / {logits[i].argmax()}')
    for i in range(BLK):
        print(f'  ref row {i} argmax {logits[i].argmax()} ({logits[i].max():.3f})')


main()
