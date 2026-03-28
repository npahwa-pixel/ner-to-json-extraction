from __future__ import annotations

import argparse
from typing import Dict, List

from ner_json.utils.io import read_jsonl


def validate_row(row: Dict[str, object]) -> List[str]:
    errors: List[str] = []
    text = str(row["text"])
    gold = row.get("gold", {})
    entities = gold.get("entities", []) if isinstance(gold, dict) else []

    seen = set()
    for i, ent in enumerate(entities):
        if not isinstance(ent, dict):
            errors.append(f"{row['id']}: entity[{i}] is not a dict")
            continue

        ent_type = ent.get("type")
        value = ent.get("value")
        start = ent.get("start")
        end = ent.get("end")

        if ent_type not in {"PER", "ORG", "LOC", "MISC"}:
            errors.append(f"{row['id']}: invalid type {ent_type}")

        if not isinstance(start, int) or not isinstance(end, int):
            errors.append(f"{row['id']}: start/end not int for entity[{i}]")
            continue

        if start < 0 or end < 0 or end < start or end > len(text):
            errors.append(f"{row['id']}: invalid span [{start}, {end}) for entity[{i}]")
            continue

        extracted = text[start:end]
        if extracted != value:
            errors.append(
                f"{row['id']}: value mismatch for entity[{i}] | expected='{value}' | actual='{extracted}'"
            )

        key = (ent_type, value, start, end)
        if key in seen:
            errors.append(f"{row['id']}: duplicate entity {key}")
        seen.add(key)

    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--max_errors", type=int, default=20)
    args = parser.parse_args()

    rows = list(read_jsonl(args.input_file))
    total_errors = 0
    shown = 0

    for row in rows:
        errs = validate_row(row)
        total_errors += len(errs)
        for err in errs:
            if shown < args.max_errors:
                print(err)
                shown += 1

    if total_errors == 0:
        print(f"Validation passed: {len(rows)} rows checked, 0 errors")
    else:
        print(f"Validation failed: {len(rows)} rows checked, {total_errors} errors")


if __name__ == "__main__":
    main()
