#!/usr/bin/env python3
"""numpy 参考实现：Qwen3-ASR LLM（F32 激活）prefill + decode，逐阶段与 HTP 图对拍。

用法:
  llmref.py <gguf> <tokens.bin> [--decode IDS] [--probe DIR] [--nkv N] [--dump PREFIX] [--embd F32.bin]

语义照 A 路线 dump 的图：
  MUL_MAT_NX(qkv+norm) → RMS_NORM+MUL(q) → ROPE(IMROPE) → HADAMARD(q) →
  HADAMARD(v) → RMS_NORM+MUL(k) → ROPE → HADAMARD(k) → SET_ROWS(k/v) →
  FLASH_ATTN_EXT(mask) → HADAMARD(kqv) → MUL_MAT+ADD(o) → norm+gate+up → swiglu → MUL_MAT+ADD(down)
  尾：GET_ROWS(h27)+GET_ROWS(x26) → ffn27 → output_norm → MUL_MAT(output.weight)
--embd 给出 [2048, T] f32 直接当输入 embd（audio 行），此时 tokens 只用于行数/位置。
--taps DIR 在各 tap 层（层输入 2/14/25，dflash2 draft 的 inject 输入）dump x 到 DIR/tap{il}.bin。
--decode 追加若干 token（KV 续写），逐个输出 argmax。
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ggufref import GGUF

EPS = 1e-6
HID, FFN, NQ, NKV, DK = 2048, 6144, 16, 8, 128
N_LAYERS, VOCAB = 28, 151936
THETA = 1e6
FA_SCALE = 1.0 / np.sqrt(DK)
SECT_DIMS = 64
TAP_LAYERS = (2, 14, 25)  # dflash2 draft 的 target hidden tap（层输入）


def rmsnorm(x, w, eps=EPS):
    r = np.sqrt((x.astype(np.float32) ** 2).mean(axis=0, keepdims=True) + eps)
    return ((x / r) * w[:, None]).astype(np.float32)


def fwht(x):
    """最后一维做 FWHT（自然序）+ 1/sqrt(n) 归一。"""
    n = x.shape[-1]
    y = np.ascontiguousarray(x, dtype=np.float32)
    h = 1
    while h < n:
        y = y.reshape(-1, 2, h)
        a = y[:, 0, :].copy()
        b = y[:, 1, :]
        y[:, 0, :] = a + b
        y[:, 1, :] = a - b
        h *= 2
    return (y.reshape(x.shape) / np.float32(np.sqrt(n))).astype(np.float32)


def rope_imrope(x, pos_t, pos_e):
    """x: [128, T] 单 head；IMROPE sectors=(24,20,20,0)。
    pos 四段 [t,h,w,e]；text token = [p,p,p,0]，audio(embd) = [p,p,p,p]（h=w=t）。
    sector j: j%3==0 → t；j%3==1 → h；j%3==2 → w（各自 < 3*sections）；其余 → e。
    text 时除 j=61,62 走 e=0 外 64 个 pair 全旋转。"""
    n = x.shape[0]
    half = n // 2
    theta_scale = THETA ** (-2.0 / n)
    out = x.copy()
    for j in range(half):
        pos = pos_t if (j % 3 == 0 or j < 60) else pos_e
        theta = pos * (theta_scale ** j)
        c = np.cos(theta).astype(np.float32)
        s = np.sin(theta).astype(np.float32)
        a, b = x[j], x[j + half]
        out[j] = a * c - b * s
        out[j + half] = a * s + b * c
    return out


def quant_q8_0(x):
    """x: [n, T] → q8_0 量化再反量化（32 一块，f16 scale）。"""
    n, t = x.shape
    b = x.reshape(n // 32, 32, t)
    d = (np.abs(b).max(axis=1) / 127.0).astype(np.float16).astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(b * inv[:, None, :]), -127, 127).astype(np.float32)
    return (q * d[:, None, :]).reshape(n, t)


class Ref:
    def __init__(self, gguf, probe=None, nkv=1024):
        self.g = GGUF(gguf)
        self.probe = probe
        self.reports = []
        self.nkv = nkv
        self.t = 0  # KV 已占用长度
        self.kv = [np.zeros((2, NKV, DK, nkv), np.float32) for _ in range(N_LAYERS)]

    def w(self, name):
        return self.g.dequant(name)

    def embd(self, ids):
        """token 行反量化（audio 行由调用方直接给 embd）。"""
        return np.concatenate([self.g.dequant('token_embd.weight', int(t), 1) for t in ids], axis=1)

    def cmp(self, name, arr):
        """arr: [ne0, T]；probe 是 [ne0, m]（m = 桶宽，含 pad 行）→ 只比前 T 列。"""
        if self.probe is None:
            return
        try:
            p = np.fromfile(f'{self.probe}/{name}.bin', dtype=np.float32)
        except FileNotFoundError:
            return
        t = arr.shape[1] if arr.ndim > 1 else 1
        r = p.reshape(-1, arr.shape[0]).T[:, :t]
        a = arr.reshape(arr.shape[0], t)
        d = float(np.abs(a - r).max())
        self.reports.append((name, d, d / (float(np.abs(r).max()) + 1e-9), float(np.abs(r).max())))

    def forward(self, x, pos_t, pos_e):
        """x: [HID, T] embd（f32）；pos_t/pos_e: [T]。KV 追加 T 行，返回最后一行的 logits。"""
        g = self.g
        T = x.shape[1]
        assert self.t + T <= self.nkv, f'kv overflow {self.t}+{T} > {self.nkv}'
        nv = self.t + T
        pos_idx = np.arange(self.t, nv)
        mask = np.where(pos_idx[None, :] <= pos_idx[:, None], 0.0, -np.inf).astype(np.float32)
        self.cmp('embd', x)
        for il in range(N_LAYERS):
            if getattr(self, 'taps', None) and il in TAP_LAYERS:
                # 行主序 [T, 2048]（与 device 的 tap 区一致：行 = token）
                x.T.astype(np.float32).tofile(f'{self.taps}/tap{il}.bin')
            p = f'blk.{il}.'
            pr = il == 0 and self.probe is not None
            xn = rmsnorm(x, self.w(p + 'attn_norm.weight'))
            q = (self.w(p + 'attn_q.weight').T @ xn).reshape(NQ, DK, T)
            k = (self.w(p + 'attn_k.weight').T @ xn).reshape(NKV, DK, T)
            v = self.w(p + 'attn_v.weight').T @ xn
            if pr:
                self.cmp('l0_q', q.reshape(NQ * DK, T))
                self.cmp('l0_k', k.reshape(NKV * DK, T))
                self.cmp('l0_v', v)
            qw = self.w(p + 'attn_q_norm.weight')
            kw = self.w(p + 'attn_k_norm.weight')
            q = np.stack([rmsnorm(q[h], qw) for h in range(NQ)])
            k = np.stack([rmsnorm(k[h], kw) for h in range(NKV)])
            q = np.stack([rope_imrope(q[h], pos_t, pos_e) for h in range(NQ)])
            k = np.stack([rope_imrope(k[h], pos_t, pos_e) for h in range(NKV)])
            q = np.stack([fwht(q[h].T).T for h in range(NQ)])        # [NQ, DK, T]
            k = np.stack([fwht(k[h].T).T for h in range(NKV)])       # [NKV, DK, T]
            v = fwht(v.reshape(NKV * 2, 64, T).transpose(0, 2, 1)).transpose(0, 2, 1).reshape(NKV * DK, T)
            if pr:
                self.cmp('l0_qh', q.reshape(NQ * DK, T))
                self.cmp('l0_kh', k.reshape(NKV * DK, T))

            kq = quant_q8_0(k.reshape(NKV * DK, T))
            vq = quant_q8_0(v)
            kc, vc = self.kv[il]
            kc[:, :, self.t:nv] = kq.reshape(NKV, DK, T)
            vc[:, :, self.t:nv] = vq.reshape(NKV, DK, T)

            ao = np.zeros((NQ, DK, T), dtype=np.float32)
            for h in range(NQ):
                s = np.einsum('dt,dn->tn', q[h], kc[h // 2, :, :nv]).astype(np.float32) * np.float32(FA_SCALE)
                s = s + mask
                s -= s.max(axis=1, keepdims=True)
                e = np.exp(s)
                p_ = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
                ao[h] = np.einsum('tn,dn->dt', p_, vc[h // 2, :, :nv])
            if pr:
                self.cmp('l0_ao', ao.reshape(NQ * DK, T))
            aov = ao.reshape(32, 64, T).transpose(0, 2, 1)
            aoh = fwht(aov).transpose(0, 2, 1).reshape(HID, T)
            if pr:
                self.cmp('l0_aoh', aoh)
            h = self.w(p + 'attn_output.weight').T @ aoh
            if il == N_LAYERS - 1:
                h27, x26 = h, x
                break
            h = h + x
            if pr:
                self.cmp('l0_h', h)
            xn2 = rmsnorm(h, self.w(p + 'ffn_norm.weight'))
            if pr:
                self.cmp('l0_xn', xn2)
            gate = self.w(p + 'ffn_gate.weight').T @ xn2
            up = self.w(p + 'ffn_up.weight').T @ xn2
            sw = (gate / (1.0 + np.exp(-gate)) * up).astype(np.float32)
            if pr:
                self.cmp('l0_sw', sw)
            x = self.w(p + 'ffn_down.weight').T @ sw + h
        self.t = nv
        self.cmp('h27', h27)
        row = -1
        t1 = h27[:, row] + x26[:, row]
        self.cmp('tail_t1', t1.reshape(HID, 1))
        fn = rmsnorm(t1[:, None], self.w('blk.27.ffn_norm.weight'))[:, 0]
        gate = self.w('blk.27.ffn_gate.weight').T @ fn
        up = self.w('blk.27.ffn_up.weight').T @ fn
        sw = (gate / (1.0 + np.exp(-gate)) * up).astype(np.float32)
        rn = (self.w('blk.27.ffn_down.weight').T @ sw + t1).astype(np.float32)
        rn = rmsnorm(rn[:, None], self.w('output_norm.weight'))[:, 0]
        self.cmp('tail_rn', rn.reshape(HID, 1))
        logits = (self.w('output.weight').T @ rn).astype(np.float32)
        self.cmp('logits', logits.reshape(VOCAB, 1))
        return logits

    def decode_step(self, tok, pos):
        x = self.g.dequant('token_embd.weight', int(tok), 1)
        return self.forward(x, np.array([pos], np.float64), np.array([0.0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gguf')
    ap.add_argument('tokens')
    ap.add_argument('--decode', default='', help='逗号分隔的 token id（在 prefill 后续写）')
    ap.add_argument('--probe')
    ap.add_argument('--nkv', type=int, default=1024)
    ap.add_argument('--dump', help='logits 输出前缀（prefill 写 <p>_pre.bin，decode 写 <p>_dec<i>.bin）')
    ap.add_argument('--embd', help='[2048, T] f32 直接当 embd（audio 行）')
    ap.add_argument('--taps', help='把 3 路 hidden tap（层输入 2/14/25）dump 到 DIR/tap{il}.bin')
    a = ap.parse_args()
    r = Ref(a.gguf, a.probe, a.nkv)
    r.taps = a.taps
    if a.taps:
        os.makedirs(a.taps, exist_ok=True)
    toks = np.fromfile(a.tokens, dtype=np.int32)
    T = len(toks)
    if a.embd:
        x = np.fromfile(a.embd, dtype=np.float32).reshape(-1, T)
        pos_t = np.arange(T, dtype=np.float64)
        pos_e = np.where(toks < 0, pos_t, 0.0)  # tokens 里负数标 audio 行
    else:
        x = r.embd(toks)
        pos_t = np.arange(T, dtype=np.float64)
        pos_e = np.zeros(T)
    logits = r.forward(x, pos_t, pos_e)
    for name, d, rel, mx in r.reports:
        print(f"{name:10s} max abs {d:12.5g}  rel {rel:10.3g}  (|ref|max {mx:.4g})")
    if a.dump:
        logits.astype(np.float32).tofile(a.dump + '_pre.bin')
    print('prefill argmax', int(np.argmax(logits)), 'max', float(logits.max()))
    if a.decode:
        for i, s in enumerate(a.decode.split(',')):
            tok = int(s)
            logits = r.decode_step(tok, T + i)
            if a.dump:
                logits.astype(np.float32).tofile(f'{a.dump}_dec{i}.bin')
            print(f'decode step {i}: in {tok} pos {T + i} -> argmax {int(np.argmax(logits))} ({float(logits.max()):.4f})')


if __name__ == '__main__':
    main()
