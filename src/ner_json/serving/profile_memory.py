from __future__ import annotations

import argparse
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from ner_json.utils.io import dump_json, read_jsonl
from ner_json.utils.modeling import load_lora_or_base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--base_model", default=None)
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--limit", type=int, default=16)
    args = parser.parse_args()

    model, tokenizer = load_lora_or_base(args.model_path, args.base_model)
    rows = list(read_jsonl(args.input_file))[: args.limit]
    prompts = [r["prompt"] for r in rows]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    with profile(activities=activities, profile_memory=True, record_shapes=True) as prof:
        with torch.no_grad():
            with record_function("forward_pass"):
                _ = model(**enc)
    summary = prof.key_averages().table(sort_by="self_cpu_memory_usage", row_limit=50)

    result = {
        "summary_table": summary,
        "max_memory_allocated": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        "max_memory_reserved": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0,
        "note": "Inspect summary_table for operator-level memory. Compare prompt batch sizes to infer whether memory is dominated by weights or activations.",
    }
    dump_json(f"{args.output_dir}/memory_profile.json", result)


if __name__ == "__main__":
    main()
