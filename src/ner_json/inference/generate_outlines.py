from __future__ import annotations

import argparse
import json
import time
from typing import Literal, List, Optional

import outlines
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from ner_json.utils.io import read_jsonl, write_jsonl


class Entity(BaseModel):
    type: Literal["PER", "ORG", "LOC", "MISC"]
    value: str
    start: int
    end: int


class ExtractionOutput(BaseModel):
    entities: List[Entity]
    confidence: float


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--error_file", default="outputs/outlines_errors_qwen.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path)

    structured_model = outlines.from_transformers(model, tokenizer)

    rows = list(read_jsonl(args.input_file))
    if args.limit is not None:
        rows = rows[: args.limit]

    out_rows = []
    err_rows = []

    for row in tqdm(rows, desc="Generating (Outlines)"):
        prompt = row["prompt"]

        start_t = time.perf_counter()
        prediction_json = None
        error_text: Optional[str] = None

        try:
            result = structured_model(
                prompt,
                ExtractionOutput,
                max_new_tokens=args.max_new_tokens,
            )

            if hasattr(result, "model_dump"):
                prediction_json = result.model_dump()
            elif isinstance(result, dict):
                prediction_json = result
            else:
                # fallback for unexpected return shapes
                prediction_json = json.loads(json.dumps(result, default=str))

        except Exception as e:
            error_text = repr(e)

        latency_ms = (time.perf_counter() - start_t) * 1000.0

        out_row = {
            "id": row["id"],
            "text": row.get("text"),
            "prediction_json": prediction_json,
            "latency_ms": latency_ms,
        }
        if "category" in row:
            out_row["category"] = row["category"]
        out_rows.append(out_row)

        if error_text is not None:
            err_rows.append(
                {
                    "id": row["id"],
                    "text": row.get("text"),
                    "prompt": prompt,
                    "error": error_text,
                }
            )

    write_jsonl(args.output_file, out_rows)
    if err_rows:
        write_jsonl(args.error_file, err_rows)
        print(f"Wrote {len(err_rows)} errors to {args.error_file}")
    else:
        print("No Outlines errors recorded")


if __name__ == "__main__":
    main()
