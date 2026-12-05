#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec 9>logs/gemma4-faroese.lock
flock -n 9 || { echo 'Gemma 4 experiment is already running.'; exit 1; }
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false FULL_LOG=1
trap 'echo "failed: $BASH_COMMAND" > logs/gemma4-faroese.status' ERR

echo baseline > logs/gemma4-faroese.status
CUDA_VISIBLE_DEVICES=0 uv run --frozen python evaluation/run.py before --config evaluation/gemma4-faroese-deepseek.yaml
echo training > logs/gemma4-faroese.status
uv run --frozen accelerate launch --multi_gpu --num_processes 3 --mixed_precision bf16 train.py --config configs/gemma4-faroese-deepseek-lora.yaml
echo merging > logs/gemma4-faroese.status
uv run --frozen python merge_adapter.py outputs/gemma4-faroese-deepseek-lora outputs/gemma4-faroese-deepseek-merged
echo evaluation > logs/gemma4-faroese.status
CUDA_VISIBLE_DEVICES=0 uv run --frozen python evaluation/run.py after --config evaluation/gemma4-faroese-deepseek.yaml
uv run --frozen python evaluation/summarize.py --config evaluation/gemma4-faroese-deepseek.yaml
echo complete > logs/gemma4-faroese.status
