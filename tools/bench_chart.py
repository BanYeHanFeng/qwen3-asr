#!/usr/bin/env python3
"""把 bench.py 的 jsonl 汇总成一张 PNG 表格（README 效果图）。
  bench_chart.py <out.png> <标签>=<jsonl> [<标签>=<jsonl> ...] [--footnote ...]
指标：CER 原始/数字抹平、单请求 mean/P50/P95、min/max、RTF、device 占用率、VmHWM、错误数。
serve 后端另有 device 占用率（jsonl 里的 device 由 DEVICE_MIB 给）/ VmHWM；云端这些列为 N/A。
"""
import json, math, os, re, statistics, sys, unicodedata
from PIL import Image, ImageDraw, ImageFont

VMEM_LIMIT = 3192.0
FONT_DIR = os.environ.get("CHART_FONT_DIR", "/root/github/LinguaGacha/public/fonts")
REG = os.path.join(FONT_DIR, "LGBaseFont-Regular.ttf")
BOLD = os.path.join(FONT_DIR, "LGBaseFont-Bold.ttf")

CN_NUM = re.compile(r"\d+(?:\.\d+)?|[零一二三四五六七八九十百千万亿两〇]+")


def norm(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(c for c in s if c.isalnum())


def norm_itn(s):
    return "".join(c for c in CN_NUM.sub("#", s) if c.isalnum() or c == "#")


def ed(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def pctl(v, p):
    v = sorted(v)
    return v[max(0, math.ceil(p / 100 * len(v)) - 1)]


def stats(path, dm=None):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    sec = [r["sec"] for r in rows]
    ed_sum = sum(r["ed"] for r in rows)
    nref = sum(r["nref"] for r in rows)
    ti = ni = 0
    for r in rows:
        rr, hh = norm_itn(r["ref"]), norm_itn(r["hyp"])
        ti += ed(rr, hh)
        ni += len(rr)
    audio = sum(r["dur"] for r in rows)
    hwm = [r["hwm"] for r in rows if r.get("hwm")]
    dm = dm or rows[0].get("device_mib")
    errs = sum(1 for r in rows if r.get("err"))
    return {
        "n": len(rows),
        "cer": f"{100 * ed_sum / nref:.2f}% ({ed_sum})",
        "cer_itn": f"{100 * ti / ni:.2f}% ({ti})",
        "mean": f"{statistics.mean(sec):.3f} s",
        "p50": f"{pctl(sec, 50):.3f} s",
        "p95": f"{pctl(sec, 95):.3f} s",
        "minmax": f"{min(sec):.3f} / {max(sec):.3f} s",
        "rtf": f"{sum(sec) / audio:.3f}",
        "dev": f"{dm:.0f} MiB / {VMEM_LIMIT:.0f} = {100 * dm / VMEM_LIMIT:.1f}%" if dm else "N/A（云端）",
        "hwm": f"{max(hwm):.0f} MiB" if hwm else "N/A",
        "errs": str(errs),
    }


def main():
    out_png = sys.argv[1]
    args = sys.argv[2:]
    footnote = None
    if "--footnote" in args:
        i = args.index("--footnote")
        footnote = args[i + 1]
        args = args[:i]
    devs = {}
    while "--device" in args:
        i = args.index("--device")
        k, v = args[i + 1].split("=", 1)
        devs[k] = float(v)
        args = args[:i] + args[i + 2:]
    loads = {}
    while "--load" in args:
        i = args.index("--load")
        k, v = args[i + 1].split("=", 1)
        loads[k] = v
        args = args[:i] + args[i + 2:]
    cols = []
    for a in args:
        label, path = a.split("=", 1)
        st = stats(path, devs.get(label))
        st["err"] = f"{st['errs']}/{st['n']}" + (f" · load {loads[label]}" if label in loads else "")
        cols.append((label, st))
    n_all = cols[0][1]["n"]
    audio = None
    for label, p in [a.split("=", 1) for a in args]:
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        audio = sum(r["dur"] for r in rows)
    fields = [
        ("CER 原始口径", "cer"),
        ("CER 数字抹平口径", "cer_itn"),
        ("单请求均值", "mean"),
        ("P50", "p50"),
        ("P95", "p95"),
        ("min / max", "minmax"),
        ("RTF（sum sec / audio）", "rtf"),
        ("device 内存占用率", "dev"),
        ("进程 VmHWM", "hwm"),
        ("错误 / 加载", "err"),
    ]

    S = 2  # 渲染倍率
    W, pad = 1560, 64
    f_title = ImageFont.truetype(BOLD, 34 * S)
    f_head = ImageFont.truetype(REG, 17 * S)
    f_row = ImageFont.truetype(REG, 18 * S)
    f_val = ImageFont.truetype(REG, 18 * S)
    f_valb = ImageFont.truetype(BOLD, 18 * S)
    f_sub = ImageFont.truetype(REG, 16 * S)

    col_label_w = 360
    ncol = len(cols)
    col_w = (W - 2 * pad - col_label_w) // ncol
    row_h = 62
    title_h = 150
    f_foot = ImageFont.truetype(REG, 15 * S)
    foot_lines = []
    if footnote:
        scratch = ImageDraw.Draw(Image.new("RGB", (10, 10)))
        cur = ""
        for tok in footnote.split(" "):
            cand = (cur + " " + tok).strip()
            if scratch.textlength(cand, font=f_foot) > (W - 2 * pad) * S and cur:
                foot_lines.append(cur)
                cur = tok
            else:
                cur = cand
        if cur:
            foot_lines.append(cur)
        # 中文长段没有空格：按字符再切一遍超宽行
        fixed = []
        for ln in foot_lines:
            while scratch.textlength(ln, font=f_foot) > (W - 2 * pad) * S:
                lo, hi = 1, len(ln)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if scratch.textlength(ln[:mid], font=f_foot) <= (W - 2 * pad) * S:
                        lo = mid
                    else:
                        hi = mid - 1
                fixed.append(ln[:lo])
                ln = ln[lo:]
            fixed.append(ln)
        foot_lines = fixed
    foot_h = (30 + 26 * len(foot_lines)) if footnote else 0
    H = title_h + 46 + row_h * len(fields) + foot_h + pad

    img = Image.new("RGB", (W * S, H * S), "#ffffff")
    d = ImageDraw.Draw(img)

    def T(x, y, s, f, fill="#111111", anchor="la"):
        d.text((x * S, y * S), s, font=f, fill=fill, anchor=anchor)

    T(pad, 46, f"全量 {n_all} 后端对照（speechio_zh00019，{audio:.1f} s / 12976 字）", f_title, "#111111")
    T(pad, 100, "本地 = 部署态 serve（IQ4_XS + dflash2 投机解码 + 热词）· 云端 = qwen-audio-3.1-asr-flash · 延迟为客户端逐条 wall",
      f_sub, "#777777")

    # 表头
    y = title_h
    for ci, (label, _) in enumerate(cols):
        x = pad + col_label_w + ci * col_w
        T(x, y, label, f_head, "#6b6b6b")
    d.line([(pad * S, (y + 40) * S), ((W - pad) * S, (y + 40) * S)], fill="#d9d9d9", width=S)
    y += 46

    bold_keys = {"mean", "p50", "p95", "rtf", "cer"}
    for ri, (name, key) in enumerate(fields):
        T(pad, y + 14, name, f_row, "#555555")
        for ci, (_, st) in enumerate(cols):
            x = pad + col_label_w + ci * col_w
            f = f_valb if key in bold_keys else f_val
            T(x, y + 14, st[key], f, "#111111")
        if ri < len(fields) - 1:
            d.line([(pad * S, (y + row_h) * S), ((W - pad) * S, (y + row_h) * S)], fill="#ececec", width=S)
        y += row_h

    for fi, ln in enumerate(foot_lines):
        T(pad, y + 18 + fi * 26, ln, f_foot, "#777777")

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    img.save(out_png)
    print("written", out_png, img.size)


if __name__ == "__main__":
    main()
