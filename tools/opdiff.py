#!/usr/bin/env python3
"""Diff B' 的 op 表（qwen3-asr s13-ops 输出）与 A 的 dump（bNNNN.bin）。"""
import re, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from bdump import load as load_dump

def parse_ours(path):
    ops = []
    for line in open(path):
        m = re.match(r'op (\d+) code (\d+) params (.*?) kp (?:[0-9a-f]{8} )*src (.*?) dst (.*)$', line.strip())
        i, code, par, src, dst = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4), m.group(5)
        params = tuple(int(x) for x in par.split())
        def desc(seg):
            out = []
            for tok in seg.split():
                f = tok.split(':')
                ty, ne, nb = int(f[1]), [int(x) for x in f[2:6]], [int(x) for x in f[6:10]]
                flags = next((int(x[1:]) for x in f[10:] if x.startswith('f')), 0)
                out.append((ty, tuple(ne), tuple(nb), flags))
            return out
        ops.append((code, params, desc(src), desc(dst)))
    return ops

def from_dump(base):
    d, (names, opnames) = load_dump(base)
    T = d['tens']
    def desc(slots):
        out = []
        for s in slots:
            if s == 0xffff:
                continue
            t = T[s]
            out.append((t['ty'], tuple(t['ne']), tuple(t['nb']), t['flags']))
        return out
    ops = []
    for o in d['ops']:
        ops.append((o['opcode'], tuple(o['params'][:8]), desc(o['src']), desc(o['dst'])))
    return ops, d, names, opnames

def sig(op):
    code, params, src, dst = op
    return (code, params, tuple(src), tuple(dst))

def main(ours_path, dump_base):
    ours = parse_ours(ours_path)
    ref, d, names, opnames = from_dump(dump_base)
    print(f"ours {len(ours)} ops, ref {len(ref)} ops")
    # 按 opcode+params 序列做最长公共子序列式的对齐：先试逐条对齐
    n = max(len(ours), len(ref))
    diffs = 0
    for i in range(n):
        a = ours[i] if i < len(ours) else None
        b = ref[i] if i < len(ref) else None
        if a and b and sig(a) == sig(b):
            continue
        diffs += 1
        if diffs > 12:
            print("... 更多差异省略")
            break
        print(f"--- op {i}  (ref: {opnames.get(i,'?')})")
        for tag, op in (("ours", a), ("ref ", b)):
            if op is None:
                print(f"  {tag}: -")
                continue
            code, params, src, dst = op
            print(f"  {tag}: code {code} params {params}")
            print(f"        src {src}")
            print(f"        dst {dst}")
    if diffs == 0:
        print("op 表完全一致")
    return diffs

if __name__ == '__main__':
    sys.exit(0 if main(sys.argv[1], sys.argv[2]) == 0 else 1)
