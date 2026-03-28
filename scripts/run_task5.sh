#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
MODEL=${1:-outputs/base_lora}
BASE=${2:-Qwen/Qwen2.5-1.5B-Instruct}
python -m ner_json.serving.profile_memory --model_path "$MODEL" --base_model "$BASE" --input_file data/processed/test.jsonl --output_dir outputs/memory_profile
