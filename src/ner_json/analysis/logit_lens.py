from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Dict, List

import torch
from tqdm import tqdm

from ner_json.utils.io import dump_json, read_jsonl
from ner_json.utils.modeling import load_lora_or_base


LABELS = ["PER", "ORG", "LOC", "MISC"]


def get_input_embeddings_and_lm_head(model):
    if hasattr(model, "lm_head"):
        lm_head = model.lm_head
    elif hasattr(model, "language_model") and hasattr(model.language_model, "lm_head"):
        lm_head = model.language_model.lm_head
    else:
        raise ValueError("Could not find lm_head")
    final_norm = None
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        final_norm = model.model.norm
    elif hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        final_norm = model.transformer.ln_f
    return lm_head, final_norm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--base_model", default=None)
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    model, tokenizer = load_lora_or_base(args.model_path, args.base_model)
    lm_head, final_norm = get_input_embeddings_and_lm_head(model)
    label_token_ids = {label: tokenizer.encode(label, add_special_tokens=False)[0] for label in LABELS}
    rows = list(read_jsonl(args.input_file))[: args.limit]
    layer_scores = defaultdict(lambda: defaultdict(list))

    for row in tqdm(rows, desc="Logit lens"):
        prompt = row["prompt"]
        enc = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**enc, output_hidden_states=True)
        for layer_idx, hidden in enumerate(outputs.hidden_states[1:]):
            state = hidden[:, -1, :]
            if final_norm is not None:
                state = final_norm(state)
            logits = lm_head(state)
            probs = torch.softmax(logits, dim=-1)[0]
            for label, tok_id in label_token_ids.items():
                layer_scores[layer_idx][label].append(float(probs[tok_id].item()))

    summary = {
        str(layer): {label: sum(vals) / len(vals) for label, vals in labels.items()}
        for layer, labels in layer_scores.items()
    }
    dump_json(f"{args.output_dir}/logit_lens_summary.json", summary)


if __name__ == "__main__":
    main()
