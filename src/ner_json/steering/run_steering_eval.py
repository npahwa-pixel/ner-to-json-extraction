from __future__ import annotations

import argparse
import glob
import os
from contextlib import contextmanager
from pathlib import Path

import torch
from tqdm import tqdm

from ner_json.evaluation.metrics import score_entities_strict, score_entities_relaxed
from ner_json.inference.common import safe_json_loads
from ner_json.schema import validate_extraction
from ner_json.utils.io import dump_json, read_jsonl
from ner_json.utils.modeling import get_transformer_blocks, load_lora_or_base

SCALES = [0.5, 1.0, 1.5]


@contextmanager
def layer_additive_hook(model, layer_idx: int, vector: torch.Tensor, scale: float):
    blocks = get_transformer_blocks(model)
    block = blocks[layer_idx]
    vec = vector.to(model.device)

    def hook_fn(module, inputs, output):
        if isinstance(output, tuple):
            hidden = output[0]
            rest = output[1:]
            hidden = hidden + scale * vec.view(1, 1, -1)
            return (hidden, *rest)
        if isinstance(output, torch.Tensor):
            return output + scale * vec.view(1, 1, -1)
        return output

    handle = block.register_forward_hook(hook_fn)
    try:
        yield
    finally:
        handle.remove()


def generate(model, tokenizer, prompt: str) -> str:
    enc = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)


def extract_entities(pred_text: str) -> list[dict]:
    parsed = safe_json_loads(pred_text)
    if not isinstance(parsed, dict):
        return []
    validated = validate_extraction(parsed) if isinstance(parsed, dict) else None
    if validated is not None:
        if hasattr(validated, "model_dump"):
            return validated.model_dump().get("entities", [])
        return validated.dict().get("entities", [])
    ents = parsed.get("entities", [])
    return ents if isinstance(ents, list) else []


def to_prf(counts: dict[str, int]) -> dict[str, float]:
    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--base_model", default=None)
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--vector_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    model, tokenizer = load_lora_or_base(args.model_path, args.base_model)
    rows = list(read_jsonl(args.input_file))[: args.limit]

    vectors = {}
    for path in glob.glob(str(Path(args.vector_dir) / "layer_*_vector.pt")):
        layer = int(Path(path).stem.split("_")[1])
        vectors[layer] = torch.load(path, map_location="cpu")

    if not vectors:
        raise ValueError(f"No steering vectors found in {args.vector_dir}")

    results = {}

    for layer, vector in sorted(vectors.items()):
        for scale in SCALES:
            strict_counts = {"tp": 0, "fp": 0, "fn": 0}
            relaxed_counts = {"tp": 0, "fp": 0, "fn": 0}

            with layer_additive_hook(model, layer, vector, scale):
                for row in tqdm(rows, desc=f"Layer {layer} scale {scale}"):
                    pred_text = generate(model, tokenizer, row["prompt"])
                    pred_entities = extract_entities(pred_text)
                    gold_entities = row["gold"]["entities"]

                    strict = score_entities_strict(pred_entities, gold_entities)
                    relaxed = score_entities_relaxed(pred_entities, gold_entities)

                    for k in strict_counts:
                        strict_counts[k] += int(strict[k])
                        relaxed_counts[k] += int(relaxed[k])

            results[f"layer_{layer}_scale_{scale}"] = {
                "strict": to_prf(strict_counts),
                "relaxed": to_prf(relaxed_counts),
            }

    best_strict = max(results.items(), key=lambda kv: kv[1]["strict"]["f1"])
    best_relaxed = max(results.items(), key=lambda kv: kv[1]["relaxed"]["f1"])

    summary = {
        "results": results,
        "best_strict": {
            "config": best_strict[0],
            **best_strict[1]["strict"],
        },
        "best_relaxed": {
            "config": best_relaxed[0],
            **best_relaxed[1]["relaxed"],
        },
    }

    dump_json(f"{args.output_dir}/steering_results.json", summary)
    print(f"Saved steering results to {args.output_dir}/steering_results.json")


if __name__ == "__main__":
    main()
