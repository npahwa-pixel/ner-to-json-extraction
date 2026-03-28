#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
MODEL=${1:-outputs/base_lora}
BASE=${2:-Qwen/Qwen2.5-1.5B-Instruct}
python -m ner_json.analysis.logit_lens --model_path "$MODEL" --base_model "$BASE" --input_file data/processed/test.jsonl --output_dir outputs/logit_lens
python -m ner_json.analysis.ablate_lora --model_path "$MODEL" --base_model "$BASE" --input_file data/processed/test.jsonl --output_dir outputs/ablation
