import csv, os, sys, wave

HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) != 4:
    sys.exit("usage: merge.py <src_manifest.tsv> <dst_manifest.tsv> <out_wav_dir>")
src, dst, sub = sys.argv[1:4]
rows = list(csv.reader(open(os.path.join(HERE, src), encoding="utf-8"), delimiter="\t"))[1:]
out_dir = os.path.join(HERE, sub)
os.makedirs(out_dir, exist_ok=True)

with open(os.path.join(HERE, dst), "w", encoding="utf-8", newline="") as mf:
    w = csv.writer(mf, delimiter="\t")
    w.writerow(["utt", "speaker", "duration", "wav", "text"])
    for i in range(0, len(rows), 2):
        grp = rows[i:i + 2]
        frames = b""
        dur = 0.0
        for utt, spk, d, wav, text in grp:
            with wave.open(os.path.join(HERE, wav), "rb") as r:
                assert (r.getnchannels(), r.getsampwidth(), r.getframerate()) == (1, 2, 16000)
                frames += r.readframes(r.getnframes())
            dur += float(d)
        name = "+".join(g[0] for g in grp)
        path = os.path.join(out_dir, f"{i // 2:04d}.wav")
        with wave.open(path, "wb") as ow:
            ow.setnchannels(1)
            ow.setsampwidth(2)
            ow.setframerate(16000)
            ow.writeframes(frames)
        w.writerow([name, grp[0][1], f"{dur:.3f}", os.path.relpath(path, HERE),
                    "".join(g[4].rstrip("。，、？！") for g in grp)])

print(dst, "pairs:", (len(rows) + 1) // 2)
