from __future__ import annotations

import argparse
import random
from typing import Dict, Iterable, List

from ner_json.utils.io import read_jsonl, write_jsonl


MISSPELLINGS = {
    "Google": "Gooogle",
    "Microsoft": "Microsfot",
    "London": "Lnodon",
    "Paris": "Pariss",
    "United": "Untied",
}
ABBREVIATIONS = {
    "United Nations": "UN",
    "European Union": "EU",
    "United States": "US",
}


def replace_and_fix_offsets(text: str, entities: List[Dict[str, object]], old: str, new: str) -> tuple[str, List[Dict[str, object]]]:
    idx = text.find(old)
    if idx < 0:
        return text, entities
    delta = len(new) - len(old)
    text = text[:idx] + new + text[idx + len(old):]
    updated = []
    for ent in entities:
        ent = dict(ent)
        if ent["start"] == idx and ent["end"] == idx + len(old):
            ent["value"] = new
            ent["end"] = ent["start"] + len(new)
        elif ent["start"] > idx:
            ent["start"] += delta
            ent["end"] += delta
        updated.append(ent)
    return text, updated


def make_nested(row: Dict[str, object]) -> Dict[str, object]:
    text = row["text"] + " near New York Times Square."
    entities = list(row["gold"]["entities"])
    # Ambiguous/nested-like span challenge: keep only the harder gold entity.
    start = text.find("New York")
    if start >= 0:
        entities.append({"type": "LOC", "value": "New York", "start": start, "end": start + len("New York")})
    row = dict(row)
    row["text"] = text
    row["prompt"] = row["prompt"].split("Text:\n")[0] + f"Text:\n{text}\nJSON:\n"
    row["target"] = row["target"]
    row["gold"] = {"entities": entities, "confidence": 1.0}
    row["category"] = "nested_entities"
    return row


def make_abbreviation(row: Dict[str, object]) -> Dict[str, object]:
    text = row["text"]
    entities = list(row["gold"]["entities"])
    for old, new in ABBREVIATIONS.items():
        if old in text:
            text, entities = replace_and_fix_offsets(text, entities, old, new)
            break
    row = dict(row)
    row["text"] = text
    row["prompt"] = row["prompt"].split("Text:\n")[0] + f"Text:\n{text}\nJSON:\n"
    row["gold"] = {"entities": entities, "confidence": 1.0}
    row["target"] = row["target"]
    row["category"] = "abbreviations"
    return row


def make_misspelling(row: Dict[str, object]) -> Dict[str, object]:
    text = row["text"]
    entities = list(row["gold"]["entities"])
    for ent in entities:
        old = ent["value"]
        new = MISSPELLINGS.get(old)
        if new:
            text, entities = replace_and_fix_offsets(text, entities, old, new)
            break
    row = dict(row)
    row["text"] = text
    row["prompt"] = row["prompt"].split("Text:\n")[0] + f"Text:\n{text}\nJSON:\n"
    row["gold"] = {"entities": entities, "confidence": 1.0}
    row["category"] = "misspellings"
    return row


def make_ambiguous(row: Dict[str, object]) -> Dict[str, object]:
    text = row["text"] + " The reporter from New York Times arrived."
    entities = list(row["gold"]["entities"])
    start = text.find("New York Times")
    if start >= 0:
        entities.append({"type": "ORG", "value": "New York Times", "start": start, "end": start + len("New York Times")})
    row = dict(row)
    row["text"] = text
    row["prompt"] = row["prompt"].split("Text:\n")[0] + f"Text:\n{text}\nJSON:\n"
    row["gold"] = {"entities": entities, "confidence": 1.0}
    row["category"] = "ambiguous_boundaries"
    return row


def make_multilingual(row: Dict[str, object]) -> Dict[str, object]:
    text = "Hola, " + row["text"] + " नमस्ते"
    entities = []
    for ent in row["gold"]["entities"]:
        ent = dict(ent)
        ent["start"] += len("Hola, ")
        ent["end"] += len("Hola, ")
        entities.append(ent)
    row = dict(row)
    row["text"] = text
    row["prompt"] = row["prompt"].split("Text:\n")[0] + f"Text:\n{text}\nJSON:\n"
    row["gold"] = {"entities": entities, "confidence": 1.0}
    row["category"] = "multilingual"
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    rows = list(read_jsonl(args.input_file))[: args.limit]
    funcs = [make_nested, make_abbreviation, make_misspelling, make_ambiguous, make_multilingual]
    out = []
    for i, row in enumerate(rows):
        out.append(row | {"category": "original"})
        adv = funcs[i % len(funcs)](row)
        adv["id"] = f"{row['id']}-adv"
        out.append(adv)
    write_jsonl(args.output_file, out)


if __name__ == "__main__":
    main()
