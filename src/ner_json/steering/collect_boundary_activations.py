from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Dict, List

import torch
from tqdm import tqdm

from ner_json.inference.common import safe_json_loads
from ner_json.utils.io import read_jsonl
from ner_json.utils.modeling import load_lora_or_base


TARGET_LAYERS = [12, 13, 14, 15, 16]


def boundary_match_type(pred_entities: List[Dict[str, object]], gold_entities: List[Dict[str, object]]) -> str:
    pred = {(e["type"], e["start"], e["end"]) for e in pred_entities}
    gold = {(e["type"], e["start"], e["end"]) for e in gold_entities}
    if pred == gold:
        return "strict"

    def overlaps(a, b):
        return max(a[1], b[1]) < min(a[2], b[2]) and a[0] == b[0]

    if any(overlaps(p, g) for p in pred for g in gold):
        return "loose"
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--base_model", default=None)
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--limit", type=int, default=300)
    args = parser.parse_args()

    model, tokenizer = load_lora_or_base(args.model_path, args.base_model)
    rows = list(read_jsonl(args.input_file))[: args.limit]
    bucket = {"strict": defaultdict(list), "loose": defaultdict(list)}

    for row in tqdm(rows, desc="Collect activations"):
        enc = tokenizer(row["prompt"], return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=256,
                do_sample=False,
                output_hidden_states=True,
                return_dict_in_generate=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        pred_text = tokenizer.decode(gen.sequences[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        parsed = safe_json_loads(pred_text) or {"entities": []}
        label = boundary_match_type(parsed.get("entities", []), row["gold"]["entities"])
        if label not in bucket:
            continue

        # Practical approximation: use final prompt-position hidden state from the forward pass.
        with torch.no_grad():
            outputs = model(**enc, output_hidden_states=True)
        for layer_idx in TARGET_LAYERS:
            if layer_idx < len(outputs.hidden_states):
                vec = outputs.hidden_states[layer_idx][0, -1, :].detach().cpu()
                bucket[label][layer_idx].append(vec)

    save_obj = {
        "strict": {layer: torch.stack(v) for layer, v in bucket["strict"].items() if v},
        "loose": {layer: torch.stack(v) for layer, v in bucket["loose"].items() if v},
    }
    torch.save(save_obj, f"{args.output_dir}/boundary_activations.pt")


if __name__ == "__main__":
    main()
