#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
MODEL=${1:-outputs/base_lora}
BASE=${2:-Qwen/Qwen2.5-1.5B-Instruct}
python -m ner_json.steering.collect_boundary_activations --model_path "$MODEL" --base_model "$BASE" --input_file data/processed/test.jsonl --output_dir outputs/steering --limit 300
python -m ner_json.steering.compute_steering_vector --activation_file outputs/steering/boundary_activations.pt --output_dir outputs/steering
python -m ner_json.steering.run_steering_eval --model_path "$MODEL" --base_model "$BASE" --input_file data/processed/test.jsonl --vector_dir outputs/steering --output_dir outputs/steering_eval
