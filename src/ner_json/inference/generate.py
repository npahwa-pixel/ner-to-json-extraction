from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List

import torch
from tqdm import tqdm

from ner_json.inference.common import generation_confidence_from_scores, safe_json_loads
from ner_json.schema import validate_extraction
from ner_json.utils.io import read_jsonl, write_jsonl
from ner_json.utils.modeling import load_lora_or_base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--base_model", default=None)
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    model, tokenizer = load_lora_or_base(args.model_path, args.base_model)
    rows = list(read_jsonl(args.input_file))
    if args.limit:
        rows = rows[: args.limit]

    outputs = []
    for row in tqdm(rows, desc="Generating"):
        prompt = row["prompt"]
        enc = tokenizer(prompt, return_tensors="pt").to(model.device)
        start = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=max(args.temperature, 1e-5),
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        latency_ms = (time.perf_counter() - start) * 1000.0
        generated = tokenizer.decode(gen.sequences[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        parsed = safe_json_loads(generated)
        confidence = generation_confidence_from_scores(gen.scores, gen.sequences, enc["input_ids"].shape[1])
        if parsed is not None and "confidence" not in parsed:
            parsed["confidence"] = confidence
        validated = validate_extraction(parsed) if parsed is not None else None
        outputs.append({
            "id": row["id"],
            "text": row["text"],
            "prediction_text": generated,
            "prediction_json": validated.model_dump() if validated else parsed,
            "latency_ms": latency_ms,
            "category": row.get("category", "default"),
        })
    write_jsonl(args.output_file, outputs)


if __name__ == "__main__":
    main()
