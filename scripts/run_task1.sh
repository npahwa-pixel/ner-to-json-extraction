#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
MODEL=${1:-outputs/base_lora}
BASE=${2:-Qwen/Qwen2.5-1.5B-Instruct}
MERGED=${3:-outputs/base_merged}

python -m ner_json.inference.generate --model_path "$MODEL" --base_model "$BASE" --input_file data/processed/test.jsonl --output_file outputs/preds_unconstrained.jsonl
python -m ner_json.inference.generate_outlines --model_path "$MERGED" --input_file data/processed/test.jsonl --output_file outputs/preds_outlines.jsonl
python -m ner_json.evaluation.parse_and_score --pred_file outputs/preds_unconstrained.jsonl --gold_file data/processed/test.jsonl
python -m ner_json.evaluation.parse_and_score --pred_file outputs/preds_outlines.jsonl --gold_file data/processed/test.jsonl
