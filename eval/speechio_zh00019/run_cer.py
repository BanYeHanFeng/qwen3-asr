import csv, json, os, sys, time, unicodedata, urllib.request, uuid

HERE = os.path.dirname(os.path.abspath(__file__))
URL = os.environ.get("QWEN3_ASR_URL", "http://127.0.0.1:8080/v1/audio/transcriptions")
OUT = os.path.join(HERE, sys.argv[2] if len(sys.argv) > 2 else "hyp.jsonl")
MAN = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "manifest.tsv")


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


def post(path, timeout=120):
    boundary = "----qwen3asr" + uuid.uuid4().hex
    with open(path, "rb") as f:
        payload = f.read()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{os.path.basename(path)}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode() + payload + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8", "replace")).get("text", "")


rows = list(csv.reader(open(MAN, encoding="utf-8"), delimiter="\t"))[1:]
t0 = time.time()
ed_sum = nref = nchar = 0
audio_s = 0.0
with open(OUT, "w", encoding="utf-8") as out:
    for i, (utt, spk, dur, wav, ref) in enumerate(rows, 1):
        t = time.time()
        hyp = post(os.path.join(HERE, wav))
        dt = time.time() - t
        r, h = norm(ref), norm(hyp)
        d = ed(r, h)
        ed_sum += d
        nref += len(r)
        nchar += len(h)
        audio_s += float(dur)
        out.write(json.dumps({"utt": utt, "dur": float(dur), "sec": round(dt, 3),
                              "ref": ref, "hyp": hyp, "ed": d, "nref": len(r)}, ensure_ascii=False) + "\n")
        out.flush()
        if i % 25 == 0 or i == len(rows):
            el = time.time() - t0
            print(f"[{i}/{len(rows)}] wall {el:.0f}s  audio {audio_s:.0f}s  rtf {el/audio_s:.3f}  "
                  f"cer {ed_sum/nref*100:.2f}%", flush=True)
print(f"DONE wall {time.time()-t0:.0f}s  audio {audio_s:.0f}s  rtf {(time.time()-t0)/audio_s:.3f}  "
      f"CER {ed_sum/nref*100:.2f}% ({ed_sum}/{nref})", flush=True)
