from __future__ import annotations

import argparse
import os
from collections import defaultdict
from contextlib import contextmanager
from typing import Dict

from tqdm import tqdm

from ner_json.evaluation.metrics import score_by_type_strict, score_entities_strict
from ner_json.inference.common import safe_json_loads
from ner_json.schema import validate_extraction
from ner_json.utils.io import dump_json, read_jsonl
from ner_json.utils.modeling import get_transformer_blocks, load_lora_or_base


@contextmanager
def ablate_layer(model, layer_idx: int, adapter_name: str = "default"):
    changed = []
    for name, module in model.named_modules():
        if f".{layer_idx}." not in name:
            continue
        if hasattr(module, "scaling") and isinstance(module.scaling, dict) and adapter_name in module.scaling:
            old = module.scaling[adapter_name]
            module.scaling[adapter_name] = 0.0
            changed.append((module, old))
    try:
        yield
    finally:
        for module, old in changed:
            module.scaling[adapter_name] = old


def generate_one(model, tokenizer, prompt: str, max_new_tokens: int = 256):
    import torch

    enc = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)


def f1_from_counts(c: Dict[str, int]) -> float:
    p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--base_model", default=None)
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    model, tokenizer = load_lora_or_base(args.model_path, args.base_model)
    blocks = get_transformer_blocks(model)
    rows = list(read_jsonl(args.input_file))[: args.limit]

    baseline_tp_fp_fn = {"tp": 0, "fp": 0, "fn": 0}
    baseline_by_type = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for row in tqdm(rows, desc="Baseline eval"):
        pred_text = generate_one(model, tokenizer, row["prompt"])
        parsed = safe_json_loads(pred_text) or {"entities": [], "confidence": 0.0}
        validated = validate_extraction(parsed) if isinstance(parsed, dict) else None
        pred_entities = validated.model_dump()["entities"] if validated else parsed.get("entities", [])
        gold_entities = row["gold"]["entities"]

        metric = score_entities_strict(pred_entities, gold_entities)
        for k in baseline_tp_fp_fn:
            baseline_tp_fp_fn[k] += int(metric[k])

        by_type = score_by_type_strict(pred_entities, gold_entities)
        for t, m in by_type.items():
            for k in baseline_by_type[t]:
                baseline_by_type[t][k] += int(m[k])

    layer_results = {}
    critical_layers = defaultdict(list)

    for layer_idx in tqdm(range(len(blocks)), desc="Layer ablation"):
        accum = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

        with ablate_layer(model, layer_idx):
            for row in rows:
                pred_text = generate_one(model, tokenizer, row["prompt"])
                parsed = safe_json_loads(pred_text) or {"entities": [], "confidence": 0.0}
                validated = validate_extraction(parsed) if isinstance(parsed, dict) else None
                pred_entities = validated.model_dump()["entities"] if validated else parsed.get("entities", [])
                gold_entities = row["gold"]["entities"]

                by_type = score_by_type_strict(pred_entities, gold_entities)
                for t, m in by_type.items():
                    for k in accum[t]:
                        accum[t][k] += int(m[k])

        per_type_drop = {}
        for t, c in accum.items():
            base = baseline_by_type[t]
            base_f1 = f1_from_counts(base)
            f1 = f1_from_counts(c)
            drop = base_f1 - f1
            per_type_drop[t] = {
                "ablated_f1": f1,
                "baseline_f1": base_f1,
                "drop": drop,
            }
            if drop > 0.01:
                critical_layers[t].append(layer_idx)

        layer_results[str(layer_idx)] = per_type_drop

    dump_json(f"{args.output_dir}/layer_ablation.json", layer_results)
    dump_json(f"{args.output_dir}/critical_layers.json", critical_layers)
    print(f"Saved layer ablation to {args.output_dir}/layer_ablation.json")
    print(f"Saved critical layers to {args.output_dir}/critical_layers.json")


if __name__ == "__main__":
    main()
