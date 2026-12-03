#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

: "${QWEN_MODEL:?Set QWEN_MODEL to a local vision-enabled Qwen checkpoint for vLLM.}"
ocr_tag="${OCR_TAG:-q9ocr_rebuild}"
python="${VLLM_PYTHON:-$root/.venv-vllm/bin/python}"
export HF_HUB_OFFLINE=1

run_pair() {
    local tag="$1"
    shift
    "$python" src/diagnose_misconceptions.py --split train --ocr-tag "$ocr_tag" --tag "$tag" --fold-safe-examples "$@"
    "$python" src/diagnose_misconceptions.py --split test --ocr-tag "$ocr_tag" --tag "$tag" "$@"
}

run_pair q38ti2k_q9ocr_rebuild --model "$QWEN_MODEL" --image --think-budget 2048
run_pair q38q9_rebuild --model "$QWEN_MODEL"

if [[ -n "${R1_MODEL:-}" ]]; then
    run_pair r1q9_rebuild --model "$R1_MODEL" --think-budget 2048
fi
if [[ -n "${GEMMA_MODEL:-}" ]]; then
    run_pair g4q9_rebuild --model "$GEMMA_MODEL" --image
fi
