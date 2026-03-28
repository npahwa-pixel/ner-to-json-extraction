from __future__ import annotations

import argparse
import os
import statistics
import time
from pathlib import Path

from llama_cpp import Llama

from ner_json.evaluation.metrics import score_entities
from ner_json.utils.io import dump_json, read_jsonl
from ner_json.utils.text import find_first_json_block


def run_model(model_path: str, prompts: list[str], max_tokens: int = 256):
    llm = Llama(model_path=model_path, n_ctx=2048, verbose=False)
    latencies = []
    texts = []
    for prompt in prompts:
        start = time.perf_counter()
        out = llm(prompt, max_tokens=max_tokens, temperature=0.0)
        latencies.append((time.perf_counter() - start) * 1000.0)
        texts.append(out["choices"][0]["text"])
    return latencies, texts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models_dir", required=True)
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    rows = list(read_jsonl(args.input_file))[: args.limit]
    prompts = [r["prompt"] for r in rows]

    results = {}
    for gguf in Path(args.models_dir).glob("*.gguf"):
        latencies, texts = run_model(str(gguf), prompts)
        pred_entities = []
        for text in texts:
            import json
            block = find_first_json_block(text)
            try:
                payload = json.loads(block) if block else {"entities": []}
            except Exception:
                payload = {"entities": []}
            pred_entities.append(payload.get("entities", []))
        tp = fp = fn = 0
        for pred, row in zip(pred_entities, rows):
            m = score_entities(pred, row["gold"]["entities"])
            tp += m["tp"]
            fp += m["fp"]
            fn += m["fn"]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        results[gguf.name] = {
            "avg_latency_ms": sum(latencies) / len(latencies),
            "p50_latency_ms": statistics.median(latencies),
            "f1": f1,
            "model_size_bytes": os.path.getsize(gguf),
        }
    dump_json(args.output_file, results)


if __name__ == "__main__":
    main()
