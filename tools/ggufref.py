#!/usr/bin/env python3
"""极简 GGUF 读取 + Q8_0/F32 反量化（numpy 参考用）。"""
import os
import struct
import sys
import numpy as np

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_IQ4_XS = 23

_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


class GGUF:
    def __init__(self, path):
        self.path = path
        self.f = open(path, 'rb')
        magic, ver, n_tensors, n_kv = struct.unpack('<4sIQQ', self.f.read(24))
        assert magic == b'GGUF', magic
        self.kv = {}
        for _ in range(n_kv):
            klen, = struct.unpack('<Q', self.f.read(8))
            key = self.f.read(klen).decode()
            t, = struct.unpack('<I', self.f.read(4))
            self.kv[key] = self._value(t)
        self.tensors = {}
        for _ in range(n_tensors):
            nlen, = struct.unpack('<Q', self.f.read(8))
            name = self.f.read(nlen).decode()
            nd, = struct.unpack('<I', self.f.read(4))
            dims = struct.unpack(f'<{nd}Q', self.f.read(8 * nd))
            ty, off = struct.unpack('<IQ', self.f.read(12))
            self.tensors[name] = dict(ne=dims, ty=ty, off=off)
        self.data_off = (self.f.tell() + 31) // 32 * 32

    def _value(self, t):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 8: None, 9: None, 10: 8, 11: 8, 12: 8}
        if t in (8,):
            n, = struct.unpack('<Q', self.f.read(8))
            return self.f.read(n).decode()
        if t == 9:
            et, = struct.unpack('<I', self.f.read(4))
            n, = struct.unpack('<Q', self.f.read(8))
            if et == 8:
                return [self.f.read(struct.unpack('<Q', self.f.read(8))[0]).decode() for _ in range(n)]
            return self.f.read(n * sizes[et])
        fmt = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
        n, = struct.unpack('<Q', self.f.read(8)) if t in (9,) else (1,)
        v, = struct.unpack('<' + fmt[t], self.f.read(sizes[t]))
        return v

    def raw(self, name, row0=0, nrows=None):
        t = self.tensors[name]
        ne = t['ne']
        if row0 == 0 and nrows is None:
            n = int(np.prod(ne))
        else:
            n = ne[0]
        if t['ty'] == GGML_TYPE_Q8_0:
            row_bytes = (ne[0] // 32) * 34
            nrows = ne[1] if nrows is None else nrows
            self.f.seek(self.data_off + t['off'] + row0 * row_bytes)
            return self.f.read(nrows * row_bytes), ne, nrows
        if t['ty'] == GGML_TYPE_F32:
            row_bytes = ne[0] * 4
            nrows = (ne[1] if len(ne) > 1 else 1) if nrows is None else nrows
            self.f.seek(self.data_off + t['off'] + row0 * row_bytes)
            return self.f.read(nrows * row_bytes), ne, nrows
        raise NotImplementedError(f"{name}: type {t['ty']}")

    def _ggufpy(self, name, ty):
        """其他量化类型（IQ4_XS / Q5_K …）交给 llama.cpp 的 gguf-py 反量化。"""
        root = os.environ.get('LLAMA_CPP', os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../llama.cpp'))
        sys.path.insert(0, os.path.join(root, 'gguf-py'))
        from gguf import GGUFReader
        from gguf.constants import GGMLQuantizationType
        from gguf.quants import dequantize
        if not hasattr(self, '_reader'):
            self._reader = {t.name: t for t in GGUFReader(self.path).tensors}
        t = self._reader[name]
        d = dequantize(np.array(t.data), GGMLQuantizationType(ty))
        return d.reshape(int(t.shape[1]), int(t.shape[0])).T.copy()

    def dequant(self, name, row0=0, nrows=None):
        t = self.tensors[name]
        if t['ty'] == GGML_TYPE_IQ4_XS:
            ne = t['ne']
            nb = ne[0] // 256
            rb = nb * 136
            nrows_ = ne[1] if nrows is None else nrows
            self.f.seek(self.data_off + t['off'] + row0 * rb)
            raw = np.frombuffer(self.f.read(nrows_ * rb), dtype=np.uint8).reshape(nrows_, nb, 136)
            d = raw[:, :, 0:2].copy().view(np.float16).astype(np.float32).reshape(nrows_, nb)
            sh = raw[:, :, 2:4].copy().view(np.uint16).astype(np.int32).reshape(nrows_, nb)
            sl = raw[:, :, 4:8].astype(np.int32)
            qs = raw[:, :, 8:136].reshape(nrows_, nb, 8, 16)
            ls = np.empty((nrows_, nb, 8), np.int32)
            for ib in range(8):
                ls[:, :, ib] = ((sl[:, :, ib // 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4)
            dl = (d[:, :, None] * (ls - 32).astype(np.float32)).reshape(nrows_, nb, 8, 1)
            lo = _IQ4NL[qs & 0x0f]
            hi = _IQ4NL[qs >> 4]
            out = np.concatenate([lo, hi], axis=-1) * dl
            out = out.reshape(nrows_, ne[0])
            return out.T.copy() if nrows_ == 1 else out.T.copy()
        if t['ty'] not in (GGML_TYPE_F32, GGML_TYPE_Q8_0):
            assert row0 == 0 and nrows is None, 'quantized rows not supported'
            return self._ggufpy(name, t['ty'])
        buf, ne, nrows = self.raw(name, row0, nrows)
        if t['ty'] == GGML_TYPE_F32:
            a = np.frombuffer(buf, dtype=np.float32).reshape(nrows, ne[0])
            return a.T.copy().ravel() if ne[1] == 1 else a.T.copy()
        nb = ne[0] // 32
        b = np.frombuffer(buf, dtype=np.uint8).reshape(nrows, nb, 34)
        scale = b[:, :, :2].copy().view(np.float16).astype(np.float32).reshape(nrows, nb)
        q = b[:, :, 2:].copy().view(np.int8).astype(np.float32).reshape(nrows, nb, 32)
        out = (q * scale[:, :, None]).reshape(nrows, ne[0])
        return out.T.copy()

    def row_bytes(self, name):
        t = self.tensors[name]
        if t['ty'] == GGML_TYPE_Q8_0:
            return (t['ne'][0] // 32) * 34
        return t['ne'][0] * 4
