# Internship-Ds-Project-3

NER to JSON Extraction Project

This repository is a from-scratch starter implementation for the following research and engineering tasks:

1. Constrained decoding with JSON schema validation
2. Layer-wise entity type importance and targeted LoRA placement
3. Activation vector steering for entity boundaries
4. Adversarial entity recognition and robustness testing
5. Memory profiling and quantization for production extraction service

The project trains a small causal LLM with LoRA to map raw text to strict JSON:

```json
{
  "entities": [
    {"type": "PER", "value": "John", "start": 0, "end": 4}
  ],
  "confidence": 0.93
}
```


## Why this is a separate Project 3

This repository is meant to be the clean continuation of your existing **Internship-Ds-Project-2** repo.

Project 2 is mainly built around **token-classification NER** with LoRA and evaluation utilities. Project 3 changes the problem setup to **generative NER -> strict JSON extraction**, and adds five research tasks:

- constrained decoding with JSON schema validation
- layer-wise entity-type emergence and targeted LoRA placement
- activation steering for strict vs loose entity boundaries
- adversarial robustness evaluation and adversarial fine-tuning
- memory profiling, quantization, and concurrent serving

Because of that, the right approach is to keep Project 2 unchanged and build Project 3 as a new repo that reuses only the useful utilities and patterns.

## Project layout

```text
Internship-Ds-Project-3/
├── README.md
├── requirements.txt
├── configs/
│   └── base.yaml
├── data/
├── scripts/
│   ├── prepare_data.sh
│   ├── run_task1.sh
│   ├── run_task2.sh
│   ├── run_task3.sh
│   ├── run_task4.sh
│   ├── run_task5.sh
│   └── quantize_llamacpp.sh
└── src/ner_json/
    ├── schema.py
    ├── utils/
    ├── data/
    ├── training/
    ├── inference/
    ├── evaluation/
    ├── analysis/
    ├── steering/
    └── serving/
```

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

## Recommended base model

Default config uses `Qwen/Qwen2.5-1.5B-Instruct` because it is small enough to fine-tune with LoRA, works well for causal generation, and is compatible with the PEFT + Transformers workflow used here. You can swap it for TinyLlama or another causal LM.

## Step 1: Prepare CoNLL2003 -> JSONL

```bash
bash scripts/prepare_data.sh
```

This creates:

- `data/processed/train.jsonl`
- `data/processed/validation.jsonl`
- `data/processed/test.jsonl`

Each row contains:

```json
{
  "id": "train-0",
  "text": "John lives in London.",
  "prompt": "Extract named entities from the text and return strict JSON only...",
  "target": "{...}",
  "gold": {"entities": [...], "confidence": 1.0}
}
```

## Step 2: Train baseline LoRA model

```bash
python -m ner_json.training.train_lora \
  --train_file data/processed/train.jsonl \
  --validation_file data/processed/validation.jsonl \
  --model_name Qwen/Qwen2.5-1.5B-Instruct \
  --output_dir outputs/base_lora
```

## Step 3: Merge adapter for constrained decoding and deployment

```bash
python -m ner_json.training.merge_lora \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter_dir outputs/base_lora \
  --output_dir outputs/base_merged
```

## Step 4: Generate predictions and evaluate baseline

```bash
python -m ner_json.inference.generate \
  --model_path outputs/base_lora \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test.jsonl \
  --output_file outputs/preds_unconstrained.jsonl

python -m ner_json.evaluation.parse_and_score \
  --pred_file outputs/preds_unconstrained.jsonl \
  --gold_file data/processed/test.jsonl
```

---

## Task 1: Constrained decoding

### Outlines route

```bash
python -m ner_json.inference.generate_outlines \
  --model_path outputs/base_merged \
  --input_file data/processed/test.jsonl \
  --output_file outputs/preds_outlines.jsonl
```

### Guidance route

```bash
python -m ner_json.inference.generate_guidance \
  --model_path outputs/base_merged \
  --input_file data/processed/test.jsonl \
  --output_file outputs/preds_guidance.jsonl
```

### Benchmark latency and compare quality

```bash
python -m ner_json.evaluation.latency_benchmark \
  --mode unconstrained \
  --model_path outputs/base_lora \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test.jsonl \
  --limit 500

python -m ner_json.evaluation.latency_benchmark \
  --mode outlines \
  --model_path outputs/base_merged \
  --input_file data/processed/test.jsonl \
  --limit 500
```

Then score both files with `parse_and_score`.

---

## Task 2: Layer-wise importance + targeted LoRA

### Logit lens analysis

```bash
python -m ner_json.analysis.logit_lens \
  --model_path outputs/base_lora \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test.jsonl \
  --output_dir outputs/logit_lens
```

### Layer ablation

```bash
python -m ner_json.analysis.ablate_lora \
  --model_path outputs/base_lora \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test.jsonl \
  --output_dir outputs/ablation
```

### Train selective LoRA using critical layers

```bash
python -m ner_json.analysis.selective_lora_experiment \
  --critical_layers_file outputs/ablation/critical_layers.json \
  --train_file data/processed/train.jsonl \
  --validation_file data/processed/validation.jsonl \
  --model_name Qwen/Qwen2.5-1.5B-Instruct \
  --output_root outputs/selective_lora
```

---

## Task 3: Activation steering

### Collect strict vs loose examples and activations

```bash
python -m ner_json.steering.collect_boundary_activations \
  --model_path outputs/base_lora \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test.jsonl \
  --output_dir outputs/steering \
  --limit 300
```

### Compute steering vectors

```bash
python -m ner_json.steering.compute_steering_vector \
  --activation_file outputs/steering/boundary_activations.pt \
  --output_dir outputs/steering
```

### Evaluate scale sweep

```bash
python -m ner_json.steering.run_steering_eval \
  --model_path outputs/base_lora \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test.jsonl \
  --vector_dir outputs/steering \
  --output_dir outputs/steering_eval
```

---

## Task 4: Adversarial robustness

### Build adversarial dataset

```bash
python -m ner_json.data.make_adversarial \
  --input_file data/processed/test.jsonl \
  --output_file data/processed/test_adversarial.jsonl \
  --limit 100
```

### Evaluate before adversarial training

```bash
python -m ner_json.inference.generate \
  --model_path outputs/base_lora \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test_adversarial.jsonl \
  --output_file outputs/preds_adv_before.jsonl
```

### Retrain for 2 epochs on mixed clean + adversarial data

```bash
python -m ner_json.training.train_lora \
  --train_file data/processed/train_plus_adversarial.jsonl \
  --validation_file data/processed/validation.jsonl \
  --model_name Qwen/Qwen2.5-1.5B-Instruct \
  --output_dir outputs/adv_lora \
  --num_train_epochs 2
```

### Evaluate after adversarial training

Run generation again on `test_adversarial.jsonl` and compare with `parse_and_score --group_by_category`.

---

## Task 5: Memory profiling, quantization, and serving

### Profile memory with PyTorch

```bash
python -m ner_json.serving.profile_memory \
  --model_path outputs/base_lora \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --input_file data/processed/test.jsonl \
  --output_dir outputs/memory_profile
```

### Convert + quantize with llama.cpp

Use `scripts/quantize_llamacpp.sh` after merging the adapter.

### Benchmark GGUF models

```bash
python -m ner_json.serving.benchmark_quantization \
  --models_dir gguf_models \
  --input_file data/processed/test.jsonl \
  --output_file outputs/quant_benchmark.json
```

### Run concurrent extraction service

```bash
uvicorn ner_json.serving.app:app --host 0.0.0.0 --port 8000
```

### Load test concurrency levels 1 / 4 / 8 / 16

```bash
python -m ner_json.serving.load_test \
  --url http://localhost:8000/extract \
  --input_file data/processed/test.jsonl \
  --output_file outputs/load_test.json
```

---

## Important notes

1. The steering workflow is intentionally conservative: it collects hidden states from successful exact-boundary cases vs. looser-overlap cases and injects vectors at selected block outputs. This is a practical approximation, not a claim of perfect causal interpretability.
2. JSON `start` and `end` offsets are character-based with `end` exclusive.
3. If your tokenizer/model uses unusual chat formatting, update `training/prompting.py` to match the exact style.
4. For constrained decoding, merge LoRA into a full model first so Outlines and Guidance can load it more easily.
5. For Task 5, hardware strongly affects latency; record GPU/CPU type in your report.
