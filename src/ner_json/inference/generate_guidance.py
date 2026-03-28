from __future__ import annotations

import argparse
import json
import time

from guidance import assistant
from guidance import json as gjson
from guidance.models import Transformers
from pydantic import TypeAdapter
from tqdm import tqdm

from ner_json.schema import ExtractionOutput
from ner_json.utils.io import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    lm = Transformers(args.model_path)
    schema = TypeAdapter(ExtractionOutput)

    rows = list(read_jsonl(args.input_file))
    if args.limit:
        rows = rows[: args.limit]

    out = []
    for row in tqdm(rows, desc="Guidance JSON generation"):
        model = lm
        model += row["prompt"]
        start = time.perf_counter()
        with assistant():
            model += gjson(name="payload", schema=schema)
        latency_ms = (time.perf_counter() - start) * 1000.0
        payload = json.loads(model["payload"])
        out.append({
            "id": row["id"],
            "text": row["text"],
            "prediction_text": model["payload"],
            "prediction_json": payload,
            "latency_ms": latency_ms,
            "category": row.get("category", "default"),
        })
    write_jsonl(args.output_file, out)


if __name__ == "__main__":
    main()
