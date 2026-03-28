#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
mkdir -p data/raw data/processed
python -m ner_json.data.prepare_conll \
  --output_dir data/processed \
  --target_train_size 50000
