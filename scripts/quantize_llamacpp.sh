#!/usr/bin/env bash
set -euo pipefail
# Usage:
# bash scripts/quantize_llamacpp.sh /path/to/llama.cpp outputs/base_merged gguf_models/base

LLAMA_CPP_DIR=${1:?Provide llama.cpp directory}
HF_MODEL_DIR=${2:?Provide merged Hugging Face model directory}
OUT_PREFIX=${3:?Provide output prefix, e.g. gguf_models/base}

python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$HF_MODEL_DIR" --outfile "${OUT_PREFIX}-f16.gguf"
"$LLAMA_CPP_DIR/llama-quantize" "${OUT_PREFIX}-f16.gguf" "${OUT_PREFIX}-q4_k_m.gguf" q4_k_m
"$LLAMA_CPP_DIR/llama-quantize" "${OUT_PREFIX}-f16.gguf" "${OUT_PREFIX}-q5_k_m.gguf" q5_k_m
"$LLAMA_CPP_DIR/llama-quantize" "${OUT_PREFIX}-f16.gguf" "${OUT_PREFIX}-q8_0.gguf" q8_0
