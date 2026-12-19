#!/usr/bin/env python3
"""连通性比对：B' 的 op 表（s13-ops 输出，含权重名/buf+off）vs A 的 dump。
比对每个 op 的 src/dst 槽位「由谁产出」，比形状比对严格（能抓到张量接错）。"""
import re
import sys

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from bdump import load as load_dump

IO_NAMES = {
    0: 'attn_inp_kq_mask',
    524288: 'inp_pos',
    532480: 'attn_inp_k_idxs',
    540672: 'attn_inp_v_idxs',
    548864: 'out_ids',
    552960: 'l_out-26',
    4227072: 'result_output',
    4223008: 'result_output',
}


def parse_ours(path):
    ops = []
    for line in open(path):
        m = re.match(r'op (\d+) code (\d+) params (.*?) kp (?:[0-9a-f]{8} )*src (.*?) dst (.*)$', line.strip())
        i, code, par, src, dst = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4), m.group(5)
        params = tuple(int(x) for x in par.split())

        def slots(seg):
            out = []
            for tok in seg.split():
                f = tok.split(':')
                tid = int(f[0])
                ai = [k for k, x in enumerate(f) if x.startswith('@')][0]
                buf, off = f[ai][1:].split('+')
                wname = f[ai + 1] if len(f) > ai + 1 else None
                out.append((tid, int(buf), int(off), wname))
            return out

        ops.append((code, params, slots(src), slots(dst)))
    return ops


def ours_canon(ops):
    """canonical = 最近的前序写者（A 的 dump 会把同 offset+shape 的不同层张量合并成一个 id）。"""
    res = []
    prod = {}
    for i, (code, params, src, dst) in enumerate(ops):
        def canon(t):
            tid, buf, off, wname = t
            if wname:
                return 'W:' + wname
            if buf == 2:  # IO
                return 'IO:' + IO_NAMES.get(off, f'io{off}')
            if (buf, off) in prod:
                return prod[(buf, off)]
            return f'root@{buf}+{off}'
        res.append((code, params, [canon(x) for x in src], [canon(x) for x in dst]))
        for si, (tid, buf, off, wname) in enumerate(dst):
            prod[(buf, off)] = f"o{i}.{si}"
    return res


def ref_canon(base):
    d, (names, opnames) = load_dump(base)
    ops = d['ops']
    T = d['tens']
    ROOTS = {'inp_tokens', 'inp_pos', 'attn_inp_kq_mask', 'attn_inp_k_idxs', 'attn_inp_v_idxs', 'out_ids', 'l_out-26'}
    res = []
    prod = {}
    for i, o in enumerate(ops):
        def canon(s):
            key = (T[s]['bi'], T[s]['data'])
            if key in prod:
                return prod[key]
            n = names.get(s, f't{s}')
            if '.weight' in n or '.bias' in n:
                return 'W:' + n
            if n in ROOTS:
                return 'IO:' + n
            return 'UNK:' + n
        res.append((o['opcode'], tuple(o['params'][:8]), [canon(s) for s in o['src'] if s != 0xffff],
                    [canon(x) for x in o['dst'] if x != 0xffff]))
        for si, s in enumerate(o['dst']):
            if s != 0xffff:
                prod[(T[s]['bi'], T[s]['data'])] = f"o{i}.{si}"
    return res, names, opnames


def norm_src(n):
    if n.startswith('UNK:') or n.startswith('root'):
        return 'R'
    return n


def shift_name(n, delta):
    if n.startswith('o') and '.' in n:
        head, tail = n.split('.', 1)
        return f'o{int(head[1:]) + delta}.{tail}'
    return n


def main(ours_path, dump_base):
    ours = ours_canon(parse_ours(ours_path))
    ref, names, opnames = ref_canon(dump_base)
    best = None
    for off in range(-3, 4):
        mm = tot = 0
        for i in range(len(ours)):
            j = i + off
            if j < 0 or j >= len(ref):
                continue
            tot += 1
            a = ours[i]
            b = ref[j]
            if (a[0], a[1], [norm_src(shift_name(x, off)) for x in a[2]]) != (b[0], b[1], [norm_src(x) for x in b[2]]):
                mm += 1
        if best is None or mm < best[1]:
            best = (off, mm, tot)
        print(f"off {off}: {mm}/{tot} mismatch")
    off, mm, tot = best
    print(f"best off {off}: {mm}/{tot}")
    shown = 0
    for i in range(len(ours)):
        j = i + off
        if j < 0 or j >= len(ref):
            continue
        a = ours[i]
        b = ref[j]
        sa = [norm_src(shift_name(x, off)) for x in a[2]]
        da = [shift_name(x, off) for x in a[3]]
        if (a[0], a[1], sa) == (b[0], b[1], [norm_src(x) for x in b[2]]):
            continue
        shown += 1
        if shown > 10:
            print('...')
            break
        print(f"--- ours op{i} / ref op{j} ({opnames.get(j)})")
        print(f"  ours code {a[0]} params {a[1]}\n       src {sa}\n       dst {da}")
        print(f"  ref  code {b[0]} params {b[1]}\n       src {b[2]}\n       dst {b[3]}")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
