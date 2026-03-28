# Migration from Internship-Ds-Project-2 to Internship-Ds-Project-3

This note explains what to reuse from Project 2 and what to rebuild for Project 3.

## Reuse directly

- CoNLL2003 loading and preprocessing ideas
- BIO tag -> entity span conversion logic
- offset handling patterns
- evaluation/reporting patterns
- JSONL logging and lightweight UI/demo ideas

## Do not reuse as the main core

- token-classification model training (`AutoModelForTokenClassification`)
- BIO-tag inference as the final prediction path
- Project 2 output schema as-is

Project 3 needs a **causal/generative LLM** that emits JSON directly.

## File-by-file practical mapping

### From Project 2

Use the logic from these old concepts:

- `build_conll.py` -> use as reference for `src/ner_json/data/prepare_conll.py`
- `infer_service.py` span/offset logic -> reuse ideas in `src/ner_json/evaluation/metrics.py`
- `eval_conll_lora.py` -> reuse metric/reporting style only
- `output_format.py` -> reuse naming ideas only, not the exact schema

### In Project 3

Use these new files as the source of truth:

- `src/ner_json/data/prepare_conll.py`
- `src/ner_json/training/train_lora.py`
- `src/ner_json/inference/generate.py`
- `src/ner_json/inference/generate_outlines.py`
- `src/ner_json/inference/generate_guidance.py`
- `src/ner_json/evaluation/parse_and_score.py`
- `src/ner_json/analysis/logit_lens.py`
- `src/ner_json/analysis/ablate_lora.py`
- `src/ner_json/steering/*`
- `src/ner_json/serving/*`

## Recommended execution order

1. Prepare CoNLL -> JSONL dataset
2. Train baseline LoRA causal model
3. Evaluate unconstrained generation
4. Run Task 1 constrained decoding
5. Run Task 2 layer-wise analysis and selective LoRA
6. Run Task 3 steering experiments
7. Run Task 4 adversarial robustness experiments
8. Run Task 5 memory, quantization, and serving benchmarks

## Summary

Start Project 3 as a **new repo/folder**, but reuse selected ideas and helper logic from Project 2.
