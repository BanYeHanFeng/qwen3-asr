#!/bin/sh
# host 冒烟门（不碰设备）：全部 target 图 + verify 图 + draft 图（inject + main 3 档）
# → tensor/op/compute 基线 + kparams 覆盖检查 + `--all` 逐字节重解全表（求解器在 src/kpsolve.rs）。
# 改图 / 换桶后先跑这个，再在本机 NPU 跑。
# 用法: tools/smoke_host.sh [--update]   （--update 重写基线；DRAFT=<draft.gguf> 可覆盖）
set -e
S=$(cd "$(dirname "$0")/.." && pwd)
LLM=${LLM:-$S/models/Qwen3-ASR-1.7B-IQ4_XS.gguf}
MMP=${MMP:-$S/models/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf}
B=$S/target/aarch64-unknown-linux-gnu/release/qwen3-asr
DRAFT=${DRAFT:-$S/models/asr-dflash2-IQ4_XS.gguf}
BASE=$S/tools/ops_baseline.txt
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT

(cd "$S" && cargo build --release --target aarch64-unknown-linux-gnu >/dev/null)

{
    $B s13-ops "$MMP" enc "$T/ops.txt"
    for K in 256 512 1024; do $B s13-ops "$LLM" decode:$K "$T/ops.txt"; done
    for L in $(seq 64 32 448); do $B s13-ops "$LLM" prefill:$L "$T/ops.txt"; done
    $B s13-ops "$LLM" verify "$T/ops.txt"
    if [ -f "$DRAFT" ]; then
        DRAFT_GGUF=$DRAFT $B s13-ops "$LLM" draft-inject "$T/ops.txt"
        DRAFT_GGUF=$DRAFT $B s13-ops "$LLM" draft-inject8 "$T/ops.txt"
        for K in 256 512 1024; do DRAFT_GGUF=$DRAFT $B s13-ops "$LLM" draft-main:$K "$T/ops.txt"; done
    fi
} | sed -E 's/^([a-z-]+:?[0-9]*): ([0-9]+) tensors, ([0-9]+) ops, compute ([0-9]+) bytes/\1 \2 \3 \4/' > "$T/now.txt"

if [ "$1" = "--update" ]; then
    cp "$T/now.txt" "$BASE"
    echo "写 $BASE"
else
    diff -u "$BASE" "$T/now.txt" || {
        echo "FAIL: 图变了（确认后 tools/smoke_host.sh --update）"
        exit 1
    }
fi
echo "图: OK（$(wc -l < "$T/now.txt") 张）"

out=$(if [ -f "$DRAFT" ]; then DRAFT_GGUF=$DRAFT $B kp-gen "$LLM" "$MMP" "$T/kp.bin"; else $B kp-gen "$LLM" "$MMP" "$T/kp.bin"; fi)
echo "$out" | head -1
echo "$out" | grep -q "表已覆盖全部 op" || {
    echo "FAIL: kparams 表缺项（kp-gen 补表）"
    exit 1
}

if [ -f "$DRAFT" ]; then
    DRAFT_GGUF=$DRAFT $B kp-gen "$LLM" "$MMP" "$T/kp_all.bin" --all >/dev/null
else
    $B kp-gen "$LLM" "$MMP" "$T/kp_all.bin" --all >/dev/null
fi
cmp "$T/kp_all.bin" "$S/src/kparams.bin"
echo "kparams: --all 重解与 src/kparams.bin 逐字节相同"
