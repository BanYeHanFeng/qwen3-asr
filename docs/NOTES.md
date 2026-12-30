# Qwen3-ASR Rust host · 现状与交接

> 怎么跑、文件在哪、验收门、仍在生效的坑都在这里；细节历史见 git log。

## 1. 现状（真机 SM8750）

| 项 | 实测 |
|---|---|
| 质量主集 speechio_zh00019（308 pair / 2503 s / 12976 字） | **CER 3.43%（445 edit）· wall 149 s · RTF 0.060**（投机解码开、draft IQ4_XS）；同会话关 draft 对照 3.44% / 446 / 314 s / 0.125 |
| 稳定 | serve 308 次顺序请求 0 错；RSS 小（权重在 rpcmem）；89.2 °C 无降频 |
| 确定性 | 10–13 桶 ×6 轮（每轮插一次 decode）logits **0.000e0**、计算 buffer 0 op 差；多线程 encoder FA 也逐位确定 |
| 时延 | load 2.6–3.6 s；**encoder 50.2 ms/窗**；prefill **L=64 36.1 / L=128 52.8 / L=320 120.2 ms**（有热词时前缀缓存再省 5–9 ms/请求）；**decode 17.0 ms/步**（权重流 973 MB ≈ 57 GB/s，算力只占 38%）；**投机 47.1 ms/轮 → 8.1 ms/token**（draft 13.3 + verify 31.0 + inject 2.5 + selector 0.4；acc ~67% / mean len ~5.8）；verify device 24.8 ms（≈ 39 GB/s）；host 开销 ≈16 s/308 条（服务端 mel ~17 ms/req ≈5 s + write/prep 1.7 + 未归属 3.9；客户端 HTTP 侧仅 6.2 ms/req） |
| 内存 | device **1881 MiB**（无 draft **1684** = enc 486 + LLM 1087 + compute 31 + io 19.6 + kv 59；开 draft 时 draft 197）；vmem 上限 3192 |
| 代码面 | `src/` Rust ~9.9k 行（含 `kpsolve.rs` 求解器）；skel `lib/libggml-htp-v79.so` 1,444,140 B（md5 `eaf3b2970067a4c1ee49f8c92405171a`） |
| 部署 | `/opt/qwen3-asr/{bin,lib,models}` + systemd（§2.2）；带 hotwords 全量 308 **131 s / RTF 0.052 / CER 3.40%** |

- **默认权重 `models/Qwen3-ASR-1.7B-IQ4_XS.gguf`**（1.02 GiB）：LLM 194 个 matmul 权重 IQ4_XS（含 `output.weight`）+ 3 个 Q5_K（blk0-2 `ffn_down`）+ `token_embd` IQ4_XS + 113 F32；mmproj 仍 F16/Q8_0。
  prefill 走 HMX f16（权重 tile 现场 dequant）、decode（M=1）走 HVX_QUANT_BLOCK。`Qwen3-ASR-1.7B-BF16.gguf`（3.79 GiB）是全精度参考（`ggufref.py` 对拍 / 重新量化当源），不进 device。
- **kparams 表 `src/kparams.bin`**：`QKPT` v2，**313 条** = 当前 **58 张图 / 19572 op** 的 hash 并集，只覆盖 IQ4_XS 主模型（缺项直接 `kparams miss: …`）。
  图与桶：encoder 1 + decode 3 档（`n_kv` 256/512/1024）+ prefill 64..448 step 32（13 桶）+ verify（M=8 固定）+ draft inject M=64/M=8 + draft main 3 档。
  桶从 64 起（M=32 慢过 64 桶）；L=448 桶的 down 未融合（372 op，其余桶 345）；每层 13 op（`ROPE_FWHT` / `SET_ROWS_FWHT` 各替两个 op），3 路 hidden tap 各 +1 CPY。
- **前缀缓存**（`llm.rs`）：开头那串 Tok 行（system turn + 4 前缀，≥ `PREFIX_MIN_TOKS`=8）与上次逐 token 相同时 KV `[0,p)` 直接复用，只补算尾巴（投机路径同样生效）：
  draft KV 的 prompt 段全是 `inject` 逐行独立投影（不看上下文）→ 前缀相同则 `[0,p)` 行逐字节相同，prefill 只算 tail、`taps(tail)` 只读 tail 行、`inject` 的 `pos0` 从 `p` 起。
  实测 prefill 跨桶 **-8~9 ms**（160→128 / 192→160 / 128→96）、同桶 -1~2 ms；10 条音频输出与旧二进制逐字相同、接受率/mean len 完全一致。
- **投机解码**（默认关）：env `QWEN3_ASR_DRAFT=models/asr-dflash2-IQ4_XS.gguf` 开（draft 权重 150 MiB 进 device，selector 两张 41 MB 表留 Q8_0 只走 host，head/embd 共享 target 的 `output.weight` / `token_embd`）。
  `QAS_DRAFT_NOSEL=1` 退回逐位置 argmax（mean len 明显掉）；draft 来自 HF `mattymchen/Qwen3-ASR-1.7B-speculator.dflash2`（5 层 / block 8 / aux layers [2,14,25] / 词表 151936）。

## 2. 怎么跑

```
cargo build --release                                    # 默认 aarch64-linux-android（.cargo/config.toml → /root/github/toolchain/android-linker.sh）
cargo build --release --target aarch64-unknown-linux-gnu # host：构图 / sha / mel / numpy 对拍（不碰设备）
```

`src/main.rs` 子命令：

| 命令 | 用途 |
|---|---|
| `run <llm> <mmproj> <audio>... [--max-tokens 512] [--out text] [--hotwords T] [--config F]` | CLI 端到端。stdout = 文本（多文件 `path\ttext`），stderr = JSONL 诊断（`event":"log"` 的 `msg` 里有 `raw: language xx<asr_text>…`） |
| `serve <llm> <mmproj> [--host] [--port 8080] [--max-tokens N] [--hotwords T \| --hotwords-file F] [--config F]` | HTTP：`POST /v1/audio/transcriptions`（multipart `file` → `{"text":…}`）、`GET /health`；单请求串行；**服务启动即加载模型（eager），加载完才 bind 监听**；不给 gguf 取 `$QWEN3_ASR_MODELS` |
| `probe` | session 指纹：8 线程 / hvx 6 / hmx 1 / vtcm 8 MB / max_vmem |
| `s13-ops <gguf> <enc\|prefill:L\|decode:L\|verify\|draft-inject\|draft-inject8\|draft-main:L> <out.txt>` | 只构图落 op 表（host 可跑），配 `tools/opdiff.py` / `conndiff.py`；打印 `<图>: N tensors, M ops, compute B`（冒烟门读它） |
| `s16-diff <llm> <tokens.bin> [rounds] [dec]` | 确定性门：同一 prefill 连跑 N 轮（每轮插一次 decode），逐字节比 logits 与计算 buffer，打印首个飘的 op |
| `s13-decode <llm> <tokens.bin> <ref_pre\|-> <ref_dec\|-> [steps]` | prefill+decode 数值与时延；env `S13_DUMP=<dir>`、`S13_ROUNDS=N` |
| `s26-verify` / `s26-tap` / `s26-draft` | verify 8 行 argmax 对拍 / 3 路 hidden tap dump / draft（inject+block+selector）时延与对拍 |
| `s12-enc <mmproj> <wav\|mel.bin> <ref> <out.bin>` / `s12-mel <wav> <mel_ref.bin>` | 单窗 encoder / mel 对拍 |
| `s11-sha <gguf> [out]` / `s11-tile <gguf> <name> <out>` | 权重 tile / sha 自检（host 可跑） |
| `tok <text>` | tokenizer encode↔detok 往返自检 |
| `kp-gen <llm> <mmproj> [out.bin] [--all]` | 重建 kparams 表（host）：扫全部图 op hash，缺的交给 `src/kpsolve.rs`（llama.cpp `htp-kparams.cpp` 的 Rust 移植，自足无外部二进制）解；`--all` 重解全表校验 |
| `s10 <dump> <w.tiled.bin> <act.bin> <out.bin>` | 单 op 重放（fastrpc 通路自检） |

### 2.1 本机容器直连 NPU

- 设备节点：容器 `/dev` 是自建 tmpfs，要自己造 fastrpc 节点（`c 10:290..295`）；`/etc/tmpfiles.d/fastrpc.conf` 已写好。
- Android 运行时在容器根：`/system/bin/linker64`、`/system/lib64`、`/vendor/lib64`、`/apex/com.android.runtime`、`/linkerconfig`（ld.config.txt）。容器 rootfs 重建后要重拷。
- skel 目录必须给**容器内绝对路径**：`QWEN3_ASR_LIB_DIR=/root/github/qwen3-asr/lib/ qwen3-asr probe`。

### 2.2 常驻服务（/opt/qwen3-asr + systemd）

`/opt/qwen3-asr/{bin,lib,models}` 放二进制 + skel + IQ4_XS 主模型 + draft + mmproj Q8_0（可选配置文件 `/opt/qwen3-asr/config.json`，见 §2.3）；unit `qwen3-asr.service` 起
`serve --host 127.0.0.1 --port 8080 --hotwords-file /opt/qwen3-asr/hotwords.json`，Environment 设
`QWEN3_ASR_LIB_DIR` / `QWEN3_ASR_MODELS` / `QWEN3_ASR_DRAFT` / `TMPDIR`。
`systemctl start/stop/restart qwen3-asr`，`curl 127.0.0.1:8080/health` → `{"status":"ok"}`，
`QWEN3_ASR_URL=http://127.0.0.1:8080/v1/audio/transcriptions python3 tools/qwen3_asr.py http <audio>` 直连。

- **Android 目标的 `std::env::temp_dir()` 就是 `/data/local/tmp`**，容器里没这个目录 → 上传音频落盘就 500：unit 里给 `Environment=TMPDIR=/tmp/qwen3-asr` + `ExecStartPre=/bin/mkdir -p`。
- 非 16k 单声道 wav 才需要 PATH 里有 ffmpeg/ffprobe（wav 直接读）。
- 热词：`--hotwords-file`（JSON `{"words":[…],"context":"…"}`，每请求重读、改文件即生效，解析失败只告警并按无热词处理）；注入点照官方 `_build_messages`。
- **日志一律 JSONL**（默认落 `/opt/qwen3-asr/qwen3-asr.log`，见 §2.3 的 `log.file`；可按 §2.3 改级别/落盘；`src/log.rs`）：一行一个 JSON 对象 `{"ts":"YYYY-MM-DD HH:MM:SS.mmm","event":"…",…}`，`ts` 是本地时间（`src/clock.rs`；偏移取 `$TZ` → `/etc/localtime` 的 TZif footer（如 `CST-8`），无 DST 规则，解析不了退 UTC）。
  `event`：`log` = 诊断/信息/错误文本，整条消息在 `msg` 里（`elog!` = debug 诊断、`einfo!` = info 运维行、`eerr!` = error，级别见 §2.3）；`serve.request` = 每请求状态行（见下）；`prof` / `tr` = QAS_PROF / QAS_TRACE 机器行，字段化（`seq/idx/opcode/usecs/cycles`、`seq/thread/i/id/info/cycles`，一次 submit 的这批共用同一个 `ts`）。
  serve 每请求一行 `serve.request`（`/health` 不打）：`{"ts":"2026-12-23 22:41:38.250","event":"serve.request","method":"POST","path":"/v1/audio/transcriptions","status":200,"ms":328.4,"read_ms":1.2,"resp_ms":0.1,"id":41,"bytes":44044,"text":"…","ctx":44,"write_ms":0.1,"prep_ms":0.3,"transcribe_ms":162.8}`。
  `ms` 总耗时含读请求体与回包（客户端口径）；`id` = 进程内请求序号（与 /tmp 落盘名 `qwen3asr-srv-<pid>-<N>` 一致）；400/404/500 与跳过也出状态行（`error` / `skip` 字段，读请求失败时 `method`/`path` 为 null），respond 失败单独记一行；`text` 走 JSON 转义（换行 = `\n`）保证一条请求一行。

### 2.3 配置文件（config.json）

JSON，字段都可省（默认值保持旧行为），未知键忽略；模板见仓库根 `config.example.json`：

```json
{
  "log": { "enabled": true, "level": "debug", "file": "" },
  "audio_store": { "enabled": false, "dir": "" }
}
```

- 查找顺序：`--config <path>`（显式，必须可读）→ `$QWEN3_ASR_CONFIG` → `./config.json` → `<可执行文件目录>/config.json` → 都没有用默认值；读取/解析失败直接 panic（不带着错配置跑）。部署时放 `/opt/qwen3-asr/config.json`（unit 的 WorkingDirectory 下自动发现）即可。
- `log.enabled` 总开关；`log.level` = `off` / `error` / `info` / `debug`（默认 `debug`，与旧行为一致）：`error` 只出错误；`info` 出 `serve.request` 状态行 + 启动/加载行；`debug` 另含逐条诊断（`elog!` 宏、`raw:`、spec/encoder 统计、`QAS_PROF`/`QAS_TRACE` 的 `prof`/`tr`）。按行过滤，事件 JSON 结构不变。`log.file`：留空 → `<可执行文件目录>/../qwen3-asr.log`（部署布局 `/opt/qwen3-asr/bin/qwen3-asr` 即 `/opt/qwen3-asr/qwen3-asr.log`，与 `hotwords.json` 同层）；`"-"` → stderr；非空 → 追加写该路径（目录自动建）。落盘时只写文件不写 stderr（systemd 的 `StandardError=append:/var/log/...` 只再收 panic）；依赖 stderr 抓 `QAS_PROF`/诊断的用法配 `"file":"-"`。
- `audio_store.dir` 留空 → `<可执行文件目录>/../audio`（部署即 `/opt/qwen3-asr/audio`，与 `qwen3-asr.log`、`hotwords.json` 同级）；非空相对路径按进程 cwd 解析。`audio_store.enabled` 开 → 转写成功且文本非空的请求，把**原始上传文件原样**存到 `<dir>/<YYYYMMDD>/<HHMMSS-mmm>-<id>.<ext>`，并追加一行 `<dir>/metadata.jsonl`：
  `{"ts":"2026-12-29 19:41:38.250","event":"audio","id":41,"audio":"20261229/194138-250-41.wav","ext":"wav","bytes":44044,"filename":"a.wav","text":"…","ctx":44,"write_ms":0.1,"prep_ms":0.3,"transcribe_ms":162.8}`。
  `audio` 相对 `<dir>`；`filename` 是 multipart 原始文件名；静音跳过 / 失败 / 空文本不存；写盘失败只记 error 日志，不影响转写响应。
- 生效范围：`serve` 读 `log` + `audio_store`；`run` 只读 `log`；其它子命令不读配置。

## 3. 复现 / 验收

- **host 冒烟门（不碰设备）**：`tools/smoke_host.sh` —— 构建 host 二进制 → **23 张图构图**对 `tools/ops_baseline.txt` → kparams 覆盖检查（缺项 FAIL）→ `--all` 重解并与 `src/kparams.bin` 逐字节比。
  改图 / 换桶 / 换权重类型后**先跑它**（`--update` 重写基线）；默认 `LLM` 是 IQ4_XS（`LLM=` / `DRAFT=` 可覆盖）。
- **补表流程**：改图 / 换桶 / 换权重 ty 都要重算 kp：`kp-gen <llm> <mmproj> [out.bin]`（env `DRAFT_GGUF` 时含 draft 图），`--all` 只校验且必须显式给 out。
  **改了求解器的「值」而 hash 没变时** `kp-gen` 会报「缺 0」不干活 → 用 `--all` 点出不一致的 hash，把那一条从 `src/kparams.bin` 摘掉（hash 是 **u64 小端**，按 `{h:016x}` 搜不到），`cargo build` 让 `include_bytes!` 重编，再 `kp-gen`。
- **确定性门**：`s16-diff <llm> toks$L.bin 6 dec`（10 个桶，toks 自备：L 个合法 token id 写成 i32 LE；L=32 走 64 桶）。
- **CER 主集（唯一评测集）**：`python3 eval/speechio_zh00019/run_cer.py manifest_pair.tsv hyp.jsonl`（HTTP 打 serve；norm = NFKC + 小写 + 只留字母数字）；日常门跑前 100 条（~170 s），收尾跑全量 308。
  判据 **CER 同档 + 逐条 hyp diff 存档**（verify 与 decode 内核不同，近 tie 必翻字，0.62%/token）。
- **延迟分布 / 内存 / 全量 CER**：`python3 tools/bench.py serve <url> <manifest_pair.tsv> <out.jsonl>`（`api` 同口径打云端 `qwen-audio-3.1-asr-flash`，`sum` 只重算）→ mean / P50 / P95、RTF、CER、RSS/VmHWM 与 device 占用率（env `DEVICE_MIB` 覆盖，含 draft 给 2039）。
- **逐 op profiler（env 门控，不开零开销）**：`QAS_PROF=1 … 2> prof.err` → 每行 `{"ts":…,"event":"prof","seq":…,"idx":…,"opcode":…,"usecs":…,"cycles":…}`（按 opcode 自己聚合）。
- **host 侧逐段计时**：`QAS_TIME=1` → verify（run / copy / argmax）、draft（run / copy / topk）各一段；serve 每请求一行 `write / prep / transcribe ms`，`run` 每条 `mel X ms`。
- **skel 事件 trace**：`QAS_TRACE=<每线程事件数>`（走 skel `HTP_PROF_TRACE`；id 见 `htp/htp-ops.h::HTP_TRACE_EVT_*`）→ 每事件一行 `{"ts":…,"event":"tr","seq":…,"thread":…,"i":…,"id":…,"info":…,"cycles":…}`。DMA 事件多且写开销 ~0.4 µs → **配 `QAS_OPS=1,2,3` 用，只看 cycles（2.1 GHz），别用 wall 判时延**。
- **投机解码诊断**：`QAS_SPEC_DBG=1`（每轮 `[dbg] k <接受>/7 | accept … ms` + 拒绝位置 `[rej] pos <i> rank <真值在 draft top-K 里的排名，-1 = 不在候选> chose <选中候选下标>`）、`QAS_SEL_DBG=1`（每位置 `[sel] <i> <truth> <id:unary:dot …>`，离线扫 selector 权重/α 用）、`QAS_DRAFT_DBG=1`、`QAS_TIME=1`（另出 `[time2] verify prep <x> submit <y> ms n_kv <z>`）。
- **对拍参考**：`tools/ggufref.py`+`llmref.py`（numpy 参考，`--taps DIR` 出 3 路 tap）、`tools/draftref.py`、`tools/opdiff.py`、`tools/conndiff.py`、`tools/bdump.py`。

## 4. 路径速查

| 什么 | 在哪 |
|---|---|
| 仓库布局 | `src/` Rust host · `config.example.json` 配置模板 · `lib/` 冻结 skel · `models/` gguf（gitignore）· `eval/` 主集 `speechio_zh00019/` · `tools/` 冒烟门 / bench / numpy 对拍参考 / `qwen3_asr.py` client |
| 模型 | `models/`：**Qwen3-ASR-1.7B-IQ4_XS.gguf 1.02 GiB（默认）** + **Qwen3-ASR-1.7B-BF16.gguf 3.79 GiB（全精度参考）** + mmproj 339 MiB + **asr-dflash2-IQ4_XS.gguf（draft，224 MiB）**；均不入 git |
| 评测集 | `eval/speechio_zh00019/`（`manifest_pair.tsv` + `wav_pair/` + `run_cer.py` + `merge.py`） |
| skel 源码补丁 | `lib/skel-v79.patch.gz`（相对上游 `e147272` 的 `ggml-hexagon/htp` 全部改动：GELU_ERF v79 / FA 多线程 / ROPE+FWHT / SET_ROWS+FWHT / HMX 流水线阈值 m>4 / GET_ROWS flat IQ4_NL+IQ4_XS / 删 argsort+concat op 等）；改设备内核就在这上面加 |
| 工具链 | `/root/github/toolchain/`（NDK r29 + Hexagon SDK 6.7 解包；`android-linker.sh`、`gen/htp_iface_stub.c`、`rt/`） |
| Actions 节点 | `actions_agent start`（350 min 上限，会自己掉线）；镜像 `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`；`/home/runner/asr/` 有 gguf |

## 5. 踩坑清单（仍在生效的）

**通路 / 提交**
- `dspqueue_write` 的 dbuf.size 必须含每 op **232 B** 的 prof 区，否则 skel 丢弃不回复 → 卡死；同一批提交**不能原地重发**（消息区按环切 8 slot）。
- `max_vmem = 3355443200 - msg_buf_size`；msg 区设 8 MiB（`Buffer::new` 另加 4K guard）→ vmem 上限 3192 MiB。
- **Android 目标的二进制 dlopen `libcdsprpc.so` 只认几个路径**：放 `/tmp` 会 not found（`/linkerconfig/ld.config.txt` namespace）→ 换二进制对照放 `target/` 或 `/opt/qwen3-asr/bin/` 下。
- skel 目录给 Android 侧路径会 `htp_iface_open failed: 0x80000406`，必须给容器内绝对路径（§2.1）。

**模型 / 数值**
- tile 布局：Q8_0 **1088 B/tile**（8×128 qs + 32×f16 scale @+1024）；float→F16 **2048 B/tile**，`tile[cp*64+row*2]` 是 **u16 下标不是字节**。
  只有 4 个张量不 tile（原样 F32）：`a.position_embd.weight`、`a.conv2d.{1,2,3}.bias`；`position_embd.weight` / `token_embd.weight` 保持 raw。
- 4 bit tile 语义（照 llama.cpp `htp-repack.cpp`）：Q4_0/IQ4_NL 576 B = 512 B nibble 平面 + 32×f16 scale @512；IQ4_XS 落盘 4.25 bpw、tile 里按 IQ4_NL 存（4.5 bpw），
  scale = `f16(d*(ls-32))`（ls 6 bit 有符号）；Q5_K 768 B = 512 nibble + 64 f16 @512 + 128 B qh 平面 @640；padding 行写 0（Q4_0 是 0x88）。
- **M-ROPE**：`inp_pos` ne = 4M，布局 `pos[j*M+i]`（j=0..3 = t/h/w/e），token 项 `[p,p,p,0]`、audio 项 `[p,p,p,p]`；ROPE type = IMROPE（mode 40，sections `[24,20,20,0]`）。填成「前 L 个 = 0..L-1」→ tensor/kp/sha 全对但 logits 全错。
- `mel_floor` = **2^-24**（不是 1e-10）；mel 参考自身噪声 ~1.4e-5，1e-6 门做不到。
- detok：GPT-2 byte-decoder，**bs 要跟 cs 一起 append**（否则只剩 188 条 → 全部回落原样输出）。
- GET_ROWS 的 kp 与表高无关（key 忽略 src ne1..3），否则 tail 的 GET_ROWS 在部分桶缺项。
- `prism.hadamard` 张量 HTP 侧不吃：HADAMARD（opcode 73）就是无旋转权重的 FWHT。
- 音频 prompt = **4 前缀 + n_audio + 11 后缀**（`mel.rs`：`n_audio = Σ_windows tokens_for_frames(min(800, rem))`）；热词 context 走 system turn 拼在最前，超桶上限自动截断。
- decode 图 n_kv 取第一个 ≥ `round_up(pos+1, 256)` 的档（256/512/1024）；prefill 桶顶 448 行 = 4 窗 = 30 s，切点别漂。
- 近 tie 就是近 tie：换内核（verify HMX f16 vs decode HVX 量化）、换量化、换桶都会在 top2 gap ≤0.001 处翻字（~0.6%/token）→ 质量门只认 CER 同档 + hyp diff。

**skel 构建 / kp 表**
- 构建链：在 Actions amd64 + docker `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`（本容器是 aarch64，跑不了 docker）：
  `cp docs/backend/snapdragon/CMakeUserPresets.json .` → `cmake --preset arm64-android-snapdragon-release -B build` → `cmake --build build --target htp-v79`（~70 s）→
  NDK `llvm-strip --strip-unneeded`（**必须**：`-s`/`--strip-all` 会连 `.note.llvm.compiler.ident` / `SWIV` 段一起剥掉 → 设备侧 0x80000406）。
  打包源码 tar：`--exclude=.git --exclude=./build-cpu --exclude='./build-*'`（**别用 `--exclude='build*'`**，会排掉 `common/build-info.cpp.in`、`cmake/build-info.cmake`）。
- 源码搬节点（构建 ~150 s）：节点 `git clone --depth 1` 上游后**必须** `git fetch --depth 1 origin e14727229fb6b5abacc03f2e4d77e02a3f30b861 && git checkout -f FETCH_HEAD` → 传 `lib/skel-v79.patch.gz`（`zcat … | git apply -p1`）→ 容器内 configure/build + `llvm-strip`。
  产物 md5 **跨机器不复现**（大小一致、内容差几 KB → 路径/LTO 噪声）；看大小 + 上机验数值。
  坑：docker 建的 `build/` 是 root 属主，宿主 `rm -rf` 会 Permission denied → 用容器删；宿主的 python 一行 `open(p,'w').writelines([…])` 会先把文件截空 → CMake 报 `No project() command`。
- **改 tile 描述符**：`kp-gen` 给 ggml 的 nb 必须是**连续步长** `nb[1] = row_size(ty, ne0)`（IQ4_XS 2048 列 = 1088，不是 tile 行宽 1152）；tile 步长只活在设备描述符里（hash 不含 nb）。

**性能口径**
- decode 已贴权重流带宽顶：权重 973 MB ÷ 17.0 ms ≈ 57 GB/s，`HVX_COMP` 只占 38%；`n_prefetch` 2/4/8/16 → 19.3/19.2/18.1/18.0 ms（≥8 饱和），每 tile 的 DMA 已是 1D 连续搬运 → 优化空间只剩减字节或减步数。
- **verify（M=8）与 draft inject M=8 走 HMX f16 流水线路径**（阈值 m>4）：device 24.8 ms = 973 MB ≈ **39 GB/s**，wall 30.2 ms（~5 ms 是 host 构图 + IO）；M=1 全走 HVX 量化路径不受影响。
  `GGML_HEXAGON_MM_SELECT` 换内核更慢（HVX_QUANT_ROW 45.4 / HMX_W8A8_2D 42.8 vs HMX_F16_2D 41–43）→ 别再试。
- **rpcmem 读只有 memcpy 快**（4.8 MB ≈ 1.1–1.3 ms ≈ 4 GB/s），逐元素扫/两趟就是 5–7 ms：verify / draft 的 8 行 logits 都一次 `memcpy` 再算。
- 热路径别 `chunks_exact(4)` 逐元素解 f32（整块 memcpy，`llm.rs::f32_block`）；`chunks_exact(8)` 展开也不向量化 → argmax 手写 NEON（16 元素/轮 + `vceqq` 找首个相等）、`top_k` 用「64 元素块 max（NEON）+ 只对 top-K 块精确插入」。**这套已够快，别动**（`src/llm.rs` tests 有对拍单测）；
  实测被否：argmax 单趟（4 lane 带下标）慢 3×（0.5–0.9 → 2.2 ms）、top_k 块排序早停慢（0.3–1.2 → 2.6–3.5 ms）。
- `audio::prepare` **先直接 `wav::read_wav`**（16k 单声道 s16 命中就不 spawn ffprobe）。mel 按帧并行（f64）；DFT 矩阵 k 行交错 f32 双 lane + filterbank 双 m 并行（f32→f64 无损、累加序不变）→ **bitwise 完全相同**（`mel::dft_power` 单测 + 8 条 wav 逐字节 + 全量 308 hyp 0 差），`s12-mel` 32.6 → 20.2 ms、`run` 里 mel 16.5 ms；换 FFT 还能到 ~5 ms 但改数值。
- **投机解码上限复核（2026-12-23，308 全量）**：`dflash.block_size=8` 写死在 gguf 元数据（不能扩块，mask 输入就是按 8 训的）；selector 打分 `unary + α·dot` 离线扫 α∈[0,2] 峰值就在 α=1（E[k] 5.34；α=0 = 逐位置 argmax 4.20），`SEL_K` 16→32 E[k] 5.342→5.338 无变化（真值不在 top-16 的拒绝仅 4.7%）；verify `n_kv` 256 与 512 的 submit 都是 28.51 ms（FA 不是瓶颈，KV 档位随便调没意义）。
  实测轮成本：verify 28.5 提交 + prep 0.88 + copy 0.6 + argmax 0.6 ms，draft run 10.55 + copy 0.5 + topk 0.6，inject 2.2，selector 0.3 → 每轮 ~46 ms 出 6.3 token（E[k] 5.34 + anchor）= 7.2 ms/token；权重流口径 verify 973 MB/28.5 ms ≈ 34 GB/s（HMX f16），draft 322 MB/10.55 ms ≈ 30 GB/s —— 两头都贴带宽，剩下能抠的只有 host 零点几 ms。
  做掉的两处 host 小修：draft block `block_top` 不再拷/算 row 0（anchor 自己的 logits 没人看，只搬 row 1..7）；接受后 `taps(k+1)` 只读用得上的行。全量 308 CER 3.44%（446 edit）与改前相同；同日 308 wall 141 s（改前，带 `QAS_SPEC_DBG` 打印）/ 147 s（改后，无打印）≈ 12-20 的 131 s +8%，verify submit 同步从 24.8 涨到 28.5，是环境（温度）不是改动。
- **投机循环的 host 段已经到底**（每轮 ~3 ms，占 8%）：draft 10.2（device 9.5 + copy 0.3 + topk 0.4）、verify 27.5（device 27.0 + copy 0.6–1.2 + argmax 0.4–0.9）、inject 2.0（accept + taps ~1.1 + 提交 0.9）。
  被否：inject 并进 draft main 图（一次 submit 往返只 ~0.3 ms，wall 没省）。
- 诊断 dump 时的 `num_threads` / 单 op 提交会引入 1e-7 级假差异 → **别拿单 op 提交判确定性**。
