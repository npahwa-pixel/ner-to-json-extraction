from __future__ import annotations

from typing import Dict, List, Tuple


def strict_entity_set(entities: List[Dict[str, object]]) -> set[Tuple[str, int, int, str]]:
    return {
        (
            str(e["type"]),
            int(e["start"]),
            int(e["end"]),
            str(e["value"]),
        )
        for e in entities
    }


def relaxed_entity_set(entities: List[Dict[str, object]]) -> set[Tuple[str, str]]:
    return {
        (
            str(e["type"]),
            str(e["value"]),
        )
        for e in entities
    }


def score_from_sets(pred: set, gold: set) -> Dict[str, float]:
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def score_entities_strict(
    pred_entities: List[Dict[str, object]],
    gold_entities: List[Dict[str, object]],
) -> Dict[str, float]:
    return score_from_sets(strict_entity_set(pred_entities), strict_entity_set(gold_entities))


def score_entities_relaxed(
    pred_entities: List[Dict[str, object]],
    gold_entities: List[Dict[str, object]],
) -> Dict[str, float]:
    return score_from_sets(relaxed_entity_set(pred_entities), relaxed_entity_set(gold_entities))


def score_by_type_strict(
    pred_entities: List[Dict[str, object]],
    gold_entities: List[Dict[str, object]],
) -> Dict[str, Dict[str, float]]:
    types = sorted({str(e["type"]) for e in pred_entities} | {str(e["type"]) for e in gold_entities})
    out: Dict[str, Dict[str, float]] = {}
    for t in types:
        p = [e for e in pred_entities if str(e["type"]) == t]
        g = [e for e in gold_entities if str(e["type"]) == t]
        out[t] = score_entities_strict(p, g)
    return out


def score_by_type_relaxed(
    pred_entities: List[Dict[str, object]],
    gold_entities: List[Dict[str, object]],
) -> Dict[str, Dict[str, float]]:
    types = sorted({str(e["type"]) for e in pred_entities} | {str(e["type"]) for e in gold_entities})
    out: Dict[str, Dict[str, float]] = {}
    for t in types:
        p = [e for e in pred_entities if str(e["type"]) == t]
        g = [e for e in gold_entities if str(e["type"]) == t]
        out[t] = score_entities_relaxed(p, g)
    return out


# Backward compatibility for older scripts
def score_entities(pred_entities, gold_entities):
    return score_entities_strict(pred_entities, gold_entities)
