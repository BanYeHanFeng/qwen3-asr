#!/usr/bin/env python3
"""单请求延迟分布（mean / P50 / P95）+ 内存占用率 + 全量 CER 的评测（第 3 个后端同理）。
  bench.py serve <url> <manifest.tsv> <out.jsonl>   # 打本地 serve（multipart POST）；env DEVICE_MIB 覆盖 device 内存口径
  bench.py api   <manifest.tsv> <out.jsonl>         # 打 DashScope（env DASHSCOPE_API_KEY / QWEN_AUDIO_URL）
  bench.py sum   <out.jsonl> [...]                  # 只重算汇总
latency = 客户端逐条 wall（含上传/下载）；P50/P95 = nearest-rank。CER 口径同 run_cer.py（NFKC + 小写 + 只留 alnum）。
内存：serve 采样服务端 /proc/<pid>/status（VmRSS / VmHWM，pid 由 env PID 或 `pidof qwen3-asr`），
device 占用 = env DEVICE_MIB（缺省从 journalctl -u qwen3-asr 抓最新 `device N MiB`）/ VMEM_LIMIT=3192。
"""
import base64, csv, json, math, os, re, statistics, subprocess, sys, time, unicodedata, urllib.request, uuid

VMEM_LIMIT = 3192.0
API_URL = os.environ.get("QWEN_AUDIO_URL",
                         "https://ws-x3004tliqi04to6z.cn-beijing.maas.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation")


CN_NUM = re.compile(r"\d+(?:\.\d+)?|[零一二三四五六七八九十百千万亿两〇]+")


def norm_itn(s):
    s = CN_NUM.sub("#", s)
    return "".join(c for c in s if c.isalnum() or c == "#")


def norm(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(c for c in s if c.isalnum())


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


def post_serve(url, path):
    boundary = "----bench" + uuid.uuid4().hex
    payload = open(path, "rb").read()
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{os.path.basename(path)}\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n").encode() + payload + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode("utf-8", "replace")).get("text", "")


def post_api(path):
    key = os.environ["DASHSCOPE_API_KEY"]
    b = base64.b64encode(open(path, "rb").read()).decode()
    body = {"model": "qwen-audio-3.1-asr-flash",
            "input": {"messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": "data:audio/wav;base64," + b}}]}]},
            "parameters": {"format": "wav", "sample_rate": "16000"}}
    req = urllib.request.Request(API_URL, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "X-DashScope-SSE": "disable"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode("utf-8", "replace")).get("text", "")


def rss_of(pid):
    try:
        st = open(f"/proc/{pid}/status").read()
        d = {l.split(":")[0]: float(l.split()[1]) / 1024 for l in st.splitlines() if l.split(":")[0] in ("VmRSS", "VmHWM")}
        return d.get("VmRSS"), d.get("VmHWM")
    except OSError:
        return None, None


def serve_pid():
    if os.environ.get("PID"):
        return os.environ["PID"]
    p = subprocess.run(["pidof", "qwen3-asr"], capture_output=True, text=True)
    return p.stdout.split()[0] if p.stdout.strip() else None


def device_mib():
    if os.environ.get("DEVICE_MIB"):
        return float(os.environ["DEVICE_MIB"])
    try:
        out = subprocess.run(["journalctl", "-u", "qwen3-asr", "--no-pager"], capture_output=True, text=True).stdout
        vals = [float(l.split("device ")[1].split(" MiB")[0]) for l in out.splitlines() if "device " in l]
        return vals[-1] if vals else None
    except Exception:
        return None


def run(backend, manifest, out, url=None):
    rows = list(csv.reader(open(manifest, encoding="utf-8"), delimiter="\t"))[1:]
    base = os.path.dirname(os.path.abspath(manifest))
    pid = serve_pid() if backend == "serve" else None
    dm = device_mib() if backend == "serve" else None
    rss = []
    w = open(out, "w", encoding="utf-8")
    t0 = time.time(); audio = 0.0; ed_sum = nref = errors = 0
    for i, (utt, _spk, dur, wav, ref) in enumerate(rows, 1):
        p = os.path.join(base, wav)
        t = time.time(); hyp = ""; err = None
        for attempt in range(2):
            try:
                hyp = post_serve(url, p) if backend == "serve" else post_api(p)
                err = None
                break
            except Exception as e:
                err = repr(e)[:200]; time.sleep(1)
        sec = time.time() - t
        r, h = norm(ref), norm(hyp)
        d = ed(r, h); ed_sum += d; nref += len(r)
        if err: errors += 1
        audio += float(dur)
        rec = {"utt": utt, "dur": float(dur), "sec": round(sec, 3), "ed": d, "nref": len(r), "ref": ref,
               "hyp": hyp, "err": err}
        if dm:
            rec["device_mib"] = dm
        if pid:
            cur, hwm = rss_of(pid)
            rec["rss"] = cur; rec["hwm"] = hwm
            if cur: rss.append(cur)
        w.write(json.dumps(rec, ensure_ascii=False) + "\n"); w.flush()
        if i % 25 == 0 or i == len(rows):
            print(f"[{i}/{len(rows)}] wall {time.time()-t0:.0f}s cer {100*ed_sum/nref:.2f}% errs {errors}", flush=True)
    w.close()
    return dict(backend=backend, manifest=manifest, out=out, pid=pid, rss=rss, device_mib=dm)


def summarize(out, meta=None):
    rows = [json.loads(l) for l in open(out, encoding="utf-8")]
    sec = [r["sec"] for r in rows]
    ed_sum = sum(r["ed"] for r in rows); nref = sum(r["nref"] for r in rows)
    audio = sum(r["dur"] for r in rows)
    errs = sum(1 for r in rows if r.get("err"))
    print(f"\n=== {out} ===")
    print(f"n={len(rows)}  audio={audio:.1f}s  errors={errs}")
    print(f"CER        {100*ed_sum/nref:.2f}% ({ed_sum}/{nref})")
    ti = ni = 0
    for r in rows:
        rr, hh = norm_itn(r["ref"]), norm_itn(r["hyp"])
        ti += ed(rr, hh); ni += len(rr)
    print(f"CER ITN 归一 {100*ti/ni:.2f}% ({ti}/{ni})   # 数字/中文数字都抹成 #，抹平云端 ITN 与本地中文数字的口径差")
    print(f"单请求延迟  mean {statistics.mean(sec):.3f}s  P50 {pctl(sec,50):.3f}s  P95 {pctl(sec,95):.3f}s  "
          f"min {min(sec):.3f}s  max {max(sec):.3f}s")
    print(f"RTF        sum(sec)/audio {sum(sec)/audio:.3f}")
    rss = [r["rss"] for r in rows if r.get("rss")]
    hwm = [r["hwm"] for r in rows if r.get("hwm")]
    dm = (meta or {}).get("device_mib") or (device_mib() if (rss or os.environ.get("DEVICE_MIB")) else None)
    if rss:
        print(f"服务端 RSS mean {statistics.mean(rss):.0f} MiB  peak {max(rss):.0f} MiB"
              + (f"  VmHWM {max(hwm):.0f} MiB" if hwm else ""))
    if dm:
        print(f"device 内存 {dm:.0f} MiB / vmem 上限 {VMEM_LIMIT:.0f} MiB = {100*dm/VMEM_LIMIT:.1f}%")
    if not rss and not dm:
        print("内存占用率  N/A（云端，量不到）")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "serve":
        meta = run("serve", sys.argv[3], sys.argv[4], url=sys.argv[2])
        summarize(sys.argv[4], meta)
    elif cmd == "api":
        meta = run("api", sys.argv[2], sys.argv[3])
        summarize(sys.argv[3], meta)
    elif cmd == "sum":
        for f in sys.argv[2:]:
            summarize(f)
    else:
        sys.exit(__doc__)
