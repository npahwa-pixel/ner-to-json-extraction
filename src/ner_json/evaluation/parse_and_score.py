from __future__ import annotations

import argparse
import json
from collections import defaultdict
from typing import Dict, List, Any

from ner_json.evaluation.metrics import (
    score_by_type_relaxed,
    score_by_type_strict,
    score_entities_relaxed,
    score_entities_strict,
)
from ner_json.schema import validate_extraction
from ner_json.utils.io import dump_json, read_jsonl


def normalize_payload(payload: Any) -> Any:
    if isinstance(payload, str):
        try:
            return json.loads(payload)
        except Exception:
            return payload
    return payload


def safe_pred_entities(payload: object) -> List[Dict[str, object]]:
    payload = normalize_payload(payload)
    if isinstance(payload, dict):
        entities = payload.get("entities", [])
        if isinstance(entities, list):
            return [e for e in entities if isinstance(e, dict)]
    return []


def aggregate_prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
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


def evaluate_rows(pred_rows: List[Dict[str, object]], gold_rows: List[Dict[str, object]]) -> Dict[str, object]:
    gold_by_id = {r["id"]: r for r in gold_rows}

    total = len(pred_rows)
    valid_json = 0
    schema_valid = 0
    latency_values: List[float] = []

    strict_tp = strict_fp = strict_fn = 0
    relaxed_tp = relaxed_fp = relaxed_fn = 0

    by_type_strict_accum = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    by_type_relaxed_accum = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for pred in pred_rows:
        gold = gold_by_id[pred["id"]]
        payload = normalize_payload(pred.get("prediction_json"))

        if payload is not None:
            valid_json += 1

        validated = validate_extraction(payload) if isinstance(payload, dict) else None
        if validated is not None:
            schema_valid += 1
            pred_entities = validated.model_dump()["entities"]
        else:
            pred_entities = safe_pred_entities(payload)

        gold_entities = gold["gold"]["entities"]

        strict_metric = score_entities_strict(pred_entities, gold_entities)
        relaxed_metric = score_entities_relaxed(pred_entities, gold_entities)

        strict_tp += int(strict_metric["tp"])
        strict_fp += int(strict_metric["fp"])
        strict_fn += int(strict_metric["fn"])

        relaxed_tp += int(relaxed_metric["tp"])
        relaxed_fp += int(relaxed_metric["fp"])
        relaxed_fn += int(relaxed_metric["fn"])

        by_type_strict = score_by_type_strict(pred_entities, gold_entities)
        by_type_relaxed = score_by_type_relaxed(pred_entities, gold_entities)

        for t, val in by_type_strict.items():
            by_type_strict_accum[t]["tp"] += int(val["tp"])
            by_type_strict_accum[t]["fp"] += int(val["fp"])
            by_type_strict_accum[t]["fn"] += int(val["fn"])

        for t, val in by_type_relaxed.items():
            by_type_relaxed_accum[t]["tp"] += int(val["tp"])
            by_type_relaxed_accum[t]["fp"] += int(val["fp"])
            by_type_relaxed_accum[t]["fn"] += int(val["fn"])

        latency_values.append(float(pred.get("latency_ms", 0.0)))

    strict = aggregate_prf(strict_tp, strict_fp, strict_fn)
    relaxed = aggregate_prf(relaxed_tp, relaxed_fp, relaxed_fn)

    by_type_strict_out: Dict[str, Dict[str, float]] = {}
    by_type_relaxed_out: Dict[str, Dict[str, float]] = {}

    for t, c in by_type_strict_accum.items():
        by_type_strict_out[t] = aggregate_prf(c["tp"], c["fp"], c["fn"])

    for t, c in by_type_relaxed_accum.items():
        by_type_relaxed_out[t] = aggregate_prf(c["tp"], c["fp"], c["fn"])

    return {
        "count": total,
        "json_validity": valid_json / total if total else 0.0,
        "schema_validity": schema_valid / total if total else 0.0,
        "strict": strict,
        "relaxed": relaxed,
        "precision": strict["precision"],
        "recall": strict["recall"],
        "f1": strict["f1"],
        "avg_latency_ms": sum(latency_values) / len(latency_values) if latency_values else 0.0,
        "by_type_strict": by_type_strict_out,
        "by_type_relaxed": by_type_relaxed_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_file", required=True)
    parser.add_argument("--gold_file", required=True)
    parser.add_argument("--output_file", default=None)
    parser.add_argument("--group_by_category", action="store_true")
    args = parser.parse_args()

    preds = list(read_jsonl(args.pred_file))
    golds = list(read_jsonl(args.gold_file))

    if args.group_by_category:
        categories = defaultdict(list)
        for row in preds:
            categories[row.get("category", "default")].append(row)
        results = {cat: evaluate_rows(rows, golds) for cat, rows in categories.items()}
    else:
        results = evaluate_rows(preds, golds)

    if args.output_file:
        dump_json(args.output_file, results)
    else:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
