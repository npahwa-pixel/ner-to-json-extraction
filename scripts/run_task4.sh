#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
MODEL=${1:-outputs/base_lora}
BASE=${2:-Qwen/Qwen2.5-1.5B-Instruct}
python -m ner_json.data.make_adversarial --input_file data/processed/test.jsonl --output_file data/processed/test_adversarial.jsonl --limit 100
python -m ner_json.inference.generate --model_path "$MODEL" --base_model "$BASE" --input_file data/processed/test_adversarial.jsonl --output_file outputs/preds_adv_before.jsonl
python -m ner_json.evaluation.parse_and_score --pred_file outputs/preds_adv_before.jsonl --gold_file data/processed/test_adversarial.jsonl --group_by_category
