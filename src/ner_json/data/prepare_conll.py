from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

from datasets import load_dataset

from ner_json.training.prompting import build_prompt
from ner_json.utils.io import write_jsonl
from ner_json.utils.text import conll_to_gold_json


TAGS = [
    "O",
    "B-PER", "I-PER",
    "B-ORG", "I-ORG",
    "B-LOC", "I-LOC",
    "B-MISC", "I-MISC",
]


def convert_split(rows, split_name: str) -> List[Dict[str, object]]:
    out = []
    for idx, row in enumerate(rows):
        tokens = row["tokens"]
        tags = [TAGS[i] for i in row["ner_tags"]]
        gold = conll_to_gold_json(tokens, tags)
        target = json.dumps({"entities": gold["entities"], "confidence": gold["confidence"]}, ensure_ascii=False)
        out.append({
            "id": f"{split_name}-{idx}",
            "text": gold["text"],
            "prompt": build_prompt(gold["text"]),
            "target": target,
            "gold": {"entities": gold["entities"], "confidence": gold["confidence"]},
        })
    return out


def oversample(rows: List[Dict[str, object]], target_size: int, seed: int = 42) -> List[Dict[str, object]]:
    if len(rows) >= target_size:
        return rows[:target_size]
    rnd = random.Random(seed)
    out = rows.copy()
    while len(out) < target_size:
        out.append(rnd.choice(rows))
    rnd.shuffle(out)
    for idx, row in enumerate(out):
        row = dict(row)
        row["id"] = f"train-aug-{idx}"
        out[idx] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--target_train_size", type=int, default=50000)
    args = parser.parse_args()

    ds = load_dataset("conll2003")
    train_rows = convert_split(ds["train"], "train")
    val_rows = convert_split(ds["validation"], "validation")
    test_rows = convert_split(ds["test"], "test")
    train_rows = oversample(train_rows, args.target_train_size)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "validation.jsonl", val_rows)
    write_jsonl(out_dir / "test.jsonl", test_rows)


if __name__ == "__main__":
    main()
