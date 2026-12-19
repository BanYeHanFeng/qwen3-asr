import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import uuid

MIN_DUR = 0.3
SILENCE_PEAK_DB = -60.0
SILENCE_SPLIT_NOISE = "-40dB"
SILENCE_SPLIT_MIN = 0.3
MAX_CHUNK = float(os.environ.get("QWEN3_ASR_MAX_CHUNK", "30"))
URL = os.environ.get("QWEN3_ASR_URL", "http://127.0.0.1:8080/v1/audio/transcriptions")
VERBOSE = os.environ.get("QWEN3_ASR_VERBOSE", "0") == "1"
MODELS = os.environ.get("QWEN3_ASR_MODELS", "/data/local/Droidspaces/Containers/debian13/rootfs/root/models")
MMPROJ = os.environ.get("QWEN3_ASR_MMPROJ", "mmproj-Qwen3-ASR-1.7B-Q5_0.gguf")
BIN = os.path.dirname(os.path.realpath(__file__))

CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]")
HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def die(msg, code=1):
    print(f"{PROG}: {msg}", file=sys.stderr)
    sys.exit(code)


def probe(path):
    p = _run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
              "stream=codec_name,sample_rate,channels:format=duration", "-of", "json", path])
    if p.returncode != 0:
        return None
    j = json.loads(p.stdout or "{}")
    stream = (j.get("streams") or [{}])[0]
    return {
        "codec": stream.get("codec_name"),
        "rate": int(stream.get("sample_rate") or 0),
        "channels": int(stream.get("channels") or 0),
        "dur": float((j.get("format") or {}).get("duration") or 0),
    }


def peak_db(path):
    p = _run(["ffmpeg", "-v", "info", "-nostats", "-i", path, "-af", "volumedetect", "-f", "null", "-"])
    m = re.search(r"max_volume: (-?[\d.]+) dB", p.stderr)
    return float(m.group(1)) if m else None


def silence_cuts(path):
    p = _run(["ffmpeg", "-v", "info", "-nostats", "-i", path, "-af",
              f"silencedetect=noise={SILENCE_SPLIT_NOISE}:d={SILENCE_SPLIT_MIN}", "-f", "null", "-"])
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", p.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: (-?[\d.]+)", p.stderr)]
    return [(s + e) / 2 for s, e in zip(starts, ends) if (s + e) > 0]


def segments(dur, cuts, max_chunk):
    out = []
    pos = 0.0
    while dur - pos > max_chunk:
        cands = [c for c in cuts if pos + 5.0 <= c <= pos + max_chunk * 1.5]
        cut = min(cands, key=lambda c: abs(c - (pos + max_chunk))) if cands else pos + max_chunk
        out.append((pos, cut))
        pos = cut
    out.append((pos, dur))
    return out


def looks_supported(path):
    """没有 ffmpeg 时只能靠魔数判断 miniaudio 能解的格式（wav/mp3/flac）"""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
    except OSError:
        return False
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return True
    if head[:4] == b"fLaC" or head[:3] == b"ID3":
        return True
    # MPEG 音频帧同步（11 bit）+ layer != 0（ADTS/AAC 的 layer 恒为 0，miniaudio 解不了）
    return len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0 and (head[1] & 0x06) != 0


def prepare(path, workdir):
    """音频 -> 16k 单声道 s16 wav（超长按静音切段）。返回 (chunk 路径列表, 跳过原因或 None)"""
    if not HAVE_FFMPEG:
        if not looks_supported(path):
            raise RuntimeError("没有 ffmpeg，只能直接解码 wav/mp3/flac（该格式需在装了 ffmpeg 的环境里跑）")
        return [path], None
    info = probe(path)
    if info is None:
        raise RuntimeError("无法识别的音频文件")
    if info["codec"] == "pcm_s16le" and info["rate"] == 16000 and info["channels"] == 1:
        wav = path
    else:
        wav = os.path.join(workdir, "norm.wav")
        p = _run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", path, "-vn", "-ac", "1",
                  "-ar", "16000", "-c:a", "pcm_s16le", wav])
        if p.returncode != 0:
            raise RuntimeError("ffmpeg 转码失败: " + (p.stderr.strip().splitlines() or ["?"])[-1])
    dur = info["dur"] if wav == path else probe(wav)["dur"]
    if dur < MIN_DUR:
        return [], f"时长 {dur:.2f}s < {MIN_DUR}s"
    peak = peak_db(wav)
    if peak is not None and peak < SILENCE_PEAK_DB:
        return [], f"峰值 {peak:.1f} dBFS < {SILENCE_PEAK_DB} dBFS（静音）"
    segs = segments(dur, silence_cuts(wav), MAX_CHUNK)
    if len(segs) == 1:
        return [wav], None
    chunks = []
    for i, (a, b) in enumerate(segs):
        c = os.path.join(workdir, f"chunk{i:03d}.wav")
        p = _run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}",
                  "-i", wav, "-c:a", "pcm_s16le", c])
        if p.returncode != 0:
            raise RuntimeError("ffmpeg 切段失败: " + (p.stderr.strip().splitlines() or ["?"])[-1])
        chunks.append(c)
    return chunks, None


def join_texts(texts):
    texts = [t.strip() for t in texts if t and t.strip()]
    if not texts:
        return ""
    out = texts[0]
    for t in texts[1:]:
        out += ("" if CJK.search(out[-1]) or CJK.search(t[0]) else " ") + t
    return out


def post_file(path, timeout=600):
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
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"服务不可达 ({URL}): {e.reason}")
    try:
        return json.loads(raw).get("text", "")
    except json.JSONDecodeError:
        raise RuntimeError("响应不是 JSON: " + raw[:300])


def transcribe_local(chunks, extra):
    """走 llama-mtmd-cli（单进程批量）"""
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.path.join(os.path.dirname(BIN), "lib") + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    cmd = [os.path.join(BIN, "llama-mtmd-cli"),
           "-m", os.path.join(MODELS, "Qwen3-ASR-1.7B-Q4_0.gguf"),
           "--mmproj", MMPROJ if os.path.isabs(MMPROJ) else os.path.join(MODELS, MMPROJ)]
    for c in chunks:
        cmd += ["--audio", c]
    cmd += ["-p", "Transcribe the audio.", "-n", "512", "--temp", "0",
            "-ngl", "99", "--device", "HTP0", "-c", "1024", "-ub", "128",
            "-ctk", "q8_0", "-ctv", "q8_0"]
    if VERBOSE:
        cmd.append("-v")
    cmd += extra
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    texts = re.findall(r"<asr_text>(.*)", p.stdout)
    if len(texts) != len(chunks):
        print(p.stderr[-2000:], file=sys.stderr)
        raise RuntimeError(f"llama-mtmd-cli 输出 {len(texts)} 段，预期 {len(chunks)} 段（rc={p.returncode}）")
    return texts


def main(mode, args):
    files = []
    while len(files) < len(args) and not args[len(files)].startswith("-"):
        files.append(args[len(files)])
    extra = args[len(files):]
    if mode == "http":
        extra = []
    if not files:
        die("usage: qwen3-asr[-http] <audio> [<audio>...] [args]", 2)
    for f in files:
        if not os.path.isfile(f):
            die(f"no such file: {f}", 2)
    multi = len(files) > 1
    failed = False
    with tempfile.TemporaryDirectory(prefix="qwen3asr-") as tmp:
        groups = []
        all_chunks = []
        for k, f in enumerate(files):
            workdir = os.path.join(tmp, str(k))
            os.mkdir(workdir)
            try:
                chunks, skip = prepare(f, workdir)
            except RuntimeError as e:
                chunks, skip = [], str(e)
            if skip:
                print(f"{PROG}: {f}: 跳过（{skip}）", file=sys.stderr)
            elif VERBOSE and len(chunks) > 1:
                print(f"{PROG}: {f}: 切 {len(chunks)} 段", file=sys.stderr)
            groups.append((f, chunks))
            all_chunks += chunks
        texts = []
        if all_chunks:
            try:
                if mode == "http":
                    texts = [post_file(c) for c in all_chunks]
                else:
                    texts = transcribe_local(all_chunks, extra)
            except RuntimeError as e:
                print(f"{PROG}: {e}", file=sys.stderr)
                failed = True
                texts = []
        idx = 0
        for f, chunks in groups:
            text = join_texts(texts[idx:idx + len(chunks)])
            idx += len(chunks)
            print(f"{f}\t{text}" if multi else text, flush=True)
    sys.exit(1 if failed else 0)


PROG = os.environ.get("QWEN3_ASR_PROG") or os.path.basename(sys.argv[0])
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
