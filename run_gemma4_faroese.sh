#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec 9>logs/gemma4-faroese.lock
flock -n 9 || { echo 'Gemma 4 experiment is already running.'; exit 1; }
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
trap 'echo "failed: $BASH_COMMAND" > logs/gemma4-faroese.status' ERR

echo baseline > logs/gemma4-faroese.status
uv run --frozen python evaluation/run.py before --config evaluation/gemma4-faroese-deepseek.yaml
echo training > logs/gemma4-faroese.status
uv run --frozen python train.py --config configs/gemma4-faroese-deepseek-lora.yaml
echo merging > logs/gemma4-faroese.status
uv run --frozen python merge_adapter.py outputs/gemma4-faroese-deepseek-lora outputs/gemma4-faroese-deepseek-merged
echo evaluation > logs/gemma4-faroese.status
uv run --frozen python evaluation/run.py after --config evaluation/gemma4-faroese-deepseek.yaml
uv run --frozen python evaluation/summarize.py --config evaluation/gemma4-faroese-deepseek.yaml
echo complete > logs/gemma4-faroese.status
