# NER to JSON Extraction with Qwen

A research-and-engineering project for converting Named Entity Recognition (NER) into **strict JSON extraction** using a causal language model with **LoRA fine-tuning**, **constrained decoding**, **interpretability analysis**, **robustness testing**, and **production-oriented serving + quantization**.

This repository contains the code, scripts, and experiment summaries for **Project 3**. Heavy model artifacts such as LoRA checkpoints, merged weights, and GGUF files are intentionally **not stored in GitHub** and are kept as local-only assets or published separately through Hugging Face.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Live Link](#https://npahwa-ner-json-extraction.hf.space/)
- [Why This Is a Separate Project 3](#why-this-is-a-separate-project-3)
- [Main Tasks](#main-tasks)
- [Repository Structure](#repository-structure)
- [Environment Setup](#environment-setup)
- [Base Model](#base-model)
- [Data Preparation](#data-preparation)
- [Baseline Workflow](#baseline-workflow)
- [Task 1 — Constrained Decoding](#task-1--constrained-decoding)
- [Task 2 — Layer-wise Importance and Targeted LoRA](#task-2--layer-wise-importance-and-targeted-lora)
- [Task 3 — Activation Steering](#task-3--activation-steering)
- [Task 4 — Adversarial Robustness](#task-4--adversarial-robustness)
- [Task 5 — Memory Profiling, Quantization, and Serving](#task-5--memory-profiling-quantization-and-serving)
- [Final Results Summary](#final-results-summary)
- [Reproducibility Notes](#reproducibility-notes)

---

## Project Overview

The goal of this project is to train a small causal LLM to map raw text into a **strict JSON schema** of named entities.

## Live Link

https://npahwa-ner-json-extraction.hf.space/

### Example Output
Apple was founded by Steve Jobs in California.
```json
{
  "entities": [
    {
      "type": "ORG",
      "value": "Apple",
      "start": 0,
      "end": 5
    },
    {
      "type": "PER",
      "value": "Steve Jobs",
      "start": 23,
      "end": 33
    },
    {
      "type": "LOC",
      "value": "California",
      "start": 37,
      "end": 48
    }
  ],
  "confidence": 1
}
```

The project studies the full pipeline required to make generative NER reliable and deployment-friendly:

- Constrained decoding with JSON schema validation
- Layer-wise entity-type importance and targeted LoRA placement
- Activation vector steering for entity boundaries
- Adversarial entity recognition and robustness testing
- Memory profiling, quantization, and production extraction serving

---

## Why This Is a Separate Project 3

This repository is the clean continuation of **Internship-Ds-Project-2**.

Project 2 mainly focused on **token-classification NER** with LoRA and conventional sequence-labeling evaluation. Project 3 changes the setup to **generative NER → strict JSON extraction** and expands the scope with:

- constrained decoding
- structured output validation
- layer-wise interpretability
- activation steering
- adversarial robustness
- quantization and serving benchmarks

Because of this shift in problem setup and evaluation style, Project 3 is maintained as a separate repository with its own task structure, experiment summaries, and deployment-oriented outputs.

---

## Main Tasks

### Task 1 — Constrained Decoding
Compare unconstrained decoding against structured decoding approaches such as **Outlines** and **Guidance** for better JSON validity and schema compliance.

### Task 2 — Layer-wise Importance and Targeted LoRA
Study where entity-type information emerges in the model and whether selective LoRA placement can retain most of the benefit of full LoRA.

### Task 3 — Activation Steering
Test whether activation steering can improve exact entity boundary control without full retraining.

### Task 4 — Adversarial Robustness
Measure robustness under perturbations such as abbreviations, misspellings, multilingual variants, and nested entities.

### Task 5 — Memory Profiling, Quantization, and Serving
Evaluate production-oriented behavior including memory usage, quantized inference, serving latency, and concurrency behavior.

---

## Repository Structure

```text
Internship-Ds-Project-3/
├── README.md
├── requirements.txt
├── MIGRATION_FROM_PROJECT2.md
├── .gitignore
├── configs/
│   └── base.yaml
├── data/
│   ├── manifests/
│   ├── raw/                  # local only
│   ├── processed/            # local only
│   └── samples/
├── docs/
│   ├── architecture/
│   ├── final_submission/
│   └── task_reports/
├── experiments/
│   ├── task1_constrained_decoding/
│   ├── task2_layer_importance/
│   ├── task3_activation_steering/
│   ├── task4_adversarial_robustness/
│   └── task5_serving_quantization/
├── local/
│   ├── cache/
│   ├── logs/
│   ├── models/               # local only, not committed
│   ├── runs/
│   └── tmp/
├── model_registry/
│   └── MODELS.md
├── scripts/
│   ├── prepare_data.sh
│   ├── run_task1.sh
│   ├── run_task2.sh
│   ├── run_task3.sh
│   ├── run_task4.sh
│   ├── run_task5.sh
│   └── quantize_llamacpp.sh
└── src/
    └── ner_json/
        ├── analysis/
        ├── data/
        ├── evaluation/
        ├── inference/
        ├── serving/
        ├── steering/
        ├── training/
        ├── utils/
        └── schema.py
```

## Environment Setup

Create and activate a virtual environment:

```bash
python -m venv .venv311
source .venv311/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

---

## Base Model

The default base model used in this project is:

```text
Qwen/Qwen2.5-1.5B-Instruct
```

### Why This Model Was Used

- small enough for LoRA fine-tuning on local hardware
- strong enough for JSON generation
- compatible with PEFT + Transformers
- worked well for constrained decoding and serving experiments

---

## Data Preparation

Prepare the CoNLL2003 data as JSONL:

```bash
bash scripts/prepare_data.sh
```

This creates local processed files such as:

```text
data/processed/train.jsonl
data/processed/validation.jsonl
data/processed/test.jsonl
```

Each row follows a generative extraction format like:

```json
{
  "id": "train-0",
  "text": "John lives in London.",
  "prompt": "Extract named entities from the text and return strict JSON only...",
  "target": "{...}",
  "gold": {
    "entities": [...],
    "confidence": 1.0
  }
}
```

---

## Baseline Workflow

### 1) Train the baseline LoRA model

```bash
python -m ner_json.training.train_lora \
  --train_file data/processed/train.jsonl \
  --validation_file data/processed/validation.jsonl \
  --model_name Qwen/Qwen2.5-1.5B-Instruct \
  --output_dir outputs/base_lora_qwen
```

### 2) Merge the adapter for downstream deployment / constrained decoding

```bash
python -m ner_json.training.merge_lora \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter_dir outputs/base_lora_qwen \
  --output_dir outputs/base_merged_qwen
```

### 3) Generate predictions

```bash
python -m ner_json.inference.generate \
  --model_path outputs/base_lora_qwen \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test.jsonl \
  --output_file outputs/preds_unconstrained_qwen.jsonl
```

### 4) Evaluate predictions

```bash
python -m ner_json.evaluation.parse_and_score \
  --pred_file outputs/preds_unconstrained_qwen.jsonl \
  --gold_file data/processed/test.jsonl
```

---

## Task 1 — Constrained Decoding

Task 1 compares unconstrained decoding with constrained decoding using **Outlines** and **Guidance**.

### Run Outlines

```bash
python -m ner_json.inference.generate_outlines \
  --model_path outputs/base_merged_qwen \
  --input_file data/processed/test.jsonl \
  --output_file outputs/preds_outlines_qwen.jsonl
```

### Run Guidance

```bash
python -m ner_json.inference.generate_guidance \
  --model_path outputs/base_merged_qwen \
  --input_file data/processed/test.jsonl \
  --output_file outputs/preds_guidance_qwen.jsonl
```

### Benchmark Latency

```bash
python -m ner_json.evaluation.latency_benchmark \
  --mode unconstrained \
  --model_path outputs/base_lora_qwen \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test.jsonl \
  --limit 500

python -m ner_json.evaluation.latency_benchmark \
  --mode outlines \
  --model_path outputs/base_merged_qwen \
  --input_file data/processed/test.jsonl \
  --limit 500
```

### Task 1 Artifacts

Committed summaries are available in:

```text
experiments/task1_constrained_decoding/metrics/
```

---

## Task 2 — Layer-wise Importance and Targeted LoRA

Task 2 studies where entity-type information emerges in the model and whether a compact selective-LoRA configuration can preserve most of the full-LoRA baseline.

### Run logit-lens analysis

```bash
python -m ner_json.analysis.logit_lens \
  --model_path outputs/base_lora_qwen \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test.jsonl \
  --output_dir outputs/logit_lens_qwen
```

### Run layer-wise LoRA ablation

```bash
python -m ner_json.analysis.ablate_lora \
  --model_path outputs/base_lora_qwen \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test.jsonl \
  --output_dir outputs/ablation_qwen
```

### Train selective LoRA

```bash
python -m ner_json.analysis.selective_lora_experiment \
  --critical_layers_file outputs/ablation_qwen/critical_layers.json \
  --train_file data/processed/train.jsonl \
  --validation_file data/processed/validation.jsonl \
  --model_name Qwen/Qwen2.5-1.5B-Instruct \
  --output_root outputs/selective_lora_qwen_top10
```

### Task 2 Artifacts

Committed summaries are available in:

```text
experiments/task2_layer_importance/
```

---

## Task 3 — Activation Steering

Task 3 tests whether activation steering can improve exact entity boundary control without retraining.

### Collect activations

```bash
python -m ner_json.steering.collect_boundary_activations \
  --model_path outputs/base_lora_qwen \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test.jsonl \
  --output_dir outputs/steering_qwen \
  --limit 300
```

### Compute steering vectors

```bash
python -m ner_json.steering.compute_steering_vector \
  --activation_file outputs/steering_qwen/boundary_activations.pt \
  --output_dir outputs/steering_qwen
```

### Run the steering evaluation

```bash
python -m ner_json.steering.run_steering_eval \
  --model_path outputs/base_lora_qwen \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test.jsonl \
  --vector_dir outputs/steering_qwen \
  --output_dir outputs/steering_eval_qwen
```

### Task 3 Artifacts

Committed summaries are available in:

```text
experiments/task3_activation_steering/
```

---

## Task 4 — Adversarial Robustness

Task 4 measures robustness under perturbations such as abbreviations, misspellings, multilingual variants, and nested entities.

### Build adversarial data

```bash
python -m ner_json.data.make_adversarial \
  --input_file data/processed/test.jsonl \
  --output_file data/processed/test_adversarial.jsonl \
  --limit 100
```

### Evaluate before adversarial retraining

```bash
python -m ner_json.inference.generate \
  --model_path outputs/base_lora_qwen \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test_adversarial.jsonl \
  --output_file outputs/preds_adv_before_qwen.jsonl
```

### Retrain on clean + adversarial data

```bash
python -m ner_json.training.train_lora \
  --train_file data/processed/train_plus_adversarial.jsonl \
  --validation_file data/processed/validation.jsonl \
  --model_name Qwen/Qwen2.5-1.5B-Instruct \
  --output_dir outputs/adv_lora_qwen \
  --num_train_epochs 2
```

### Evaluate after retraining

Run generation again on the adversarial test set and compare the before/after metrics.

### Task 4 Artifacts

Committed summaries are available in:

```text
experiments/task4_adversarial_robustness/
```

---

## Task 5 — Memory Profiling, Quantization, and Serving

Task 5 evaluates deployment-oriented behavior: memory profiling, quantization, latency, and concurrent serving.

### Memory profiling

```bash
python -m ner_json.serving.profile_memory \
  --model_path outputs/base_lora_qwen \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test.jsonl \
  --output_dir outputs/memory_profile_qwen
```

### GGUF conversion and llama.cpp quantization

Use the local conversion / quantization workflow after merging the model.

Example helper:

```bash
bash scripts/quantize_llamacpp.sh
```

### Benchmark quantized GGUF models

```bash
python -m ner_json.serving.benchmark_quantization \
  --models_dir outputs/gguf_qwen \
  --input_file data/processed/test.jsonl \
  --output_file outputs/quant_bench_qwen/quantization_results.json
```

### Start the extraction service

```bash
uvicorn ner_json.serving.app:app --host 127.0.0.1 --port 8000
```

### Run load testing

```bash
python -m ner_json.serving.load_test \
  --url http://127.0.0.1:8000/extract \
  --input_file data/processed/test.jsonl \
  --output_file outputs/load_test_qwen/concurrency_results.json \
  --levels 1 4 8 16
```

### Task 5 Artifacts

Committed summaries are available in:

```text
experiments/task5_serving_quantization/
```

---

## Final Results Summary

### Task 1

- Guidance achieved the strongest overall extraction quality among the constrained decoding methods.
- JSON validity and schema validity were effectively perfect in the constrained runs.
- Guidance improved strict F1 over the unconstrained baseline while maintaining valid structure.

### Task 2

- Layer-wise analysis showed that entity-type information is concentrated in middle-to-late layers.
- Selective LoRA improved interpretability, but did not beat the full-LoRA baseline.

### Task 3

- Activation steering did not improve strict exact-boundary F1 over baseline.
- Moderate steering was safer than aggressive steering.

### Task 4

- Adversarial retraining improved some categories, but degraded others.
- The results showed that robustness gains were category-dependent rather than uniform.

### Task 5

- Q8_0 gave the best deployment tradeoff.
- It preserved the same F1 as F16 while being substantially smaller and faster.
- High concurrency caused latency blow-ups and timeout failures on the tested local environment.

---

## Reproducibility Notes

- Keep large artifacts local and only commit code, configs, summaries, and compact metrics.
- Use the same base model and data preparation flow before running task-specific scripts.
- Merge adapters before constrained decoding or quantization workflows.
- Store final metrics and summaries inside the corresponding `experiments/` task folders.

---

## Notes

This README is organized to serve both as:

1. a project overview for reviewers, and  
2. a practical execution guide for rerunning experiments.

If your repository contains exact metric JSON files, plots, or report PDFs, you can optionally add a final **Results Artifacts** or **Report Links** section at the end.

