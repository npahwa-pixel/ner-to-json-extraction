from __future__ import annotations

import re
from typing import Dict, List, Tuple

NO_SPACE_BEFORE = {".", ",", ":", ";", "!", "?", ")", "]", "}", "%", "'s"}
NO_SPACE_AFTER = {"(", "[", "{", "$", "#"}
CONTRACTIONS = {"'s", "'re", "'ve", "n't", "'m", "'ll", "'d"}
OPEN_QUOTES = {'``', '"', "'"}
CLOSE_QUOTES = {"''", '"', "'"}


def detokenize_with_offsets(tokens: List[str]) -> Tuple[str, List[Dict[str, int | str]]]:
    text_parts: List[str] = []
    spans: List[Dict[str, int | str]] = []
    current = 0

    def append_piece(piece: str) -> None:
        nonlocal current
        text_parts.append(piece)
        current += len(piece)

    prev = None
    for tok in tokens:
        add_space = False
        if prev is None:
            add_space = False
        elif tok in NO_SPACE_BEFORE or tok in CONTRACTIONS or tok in CLOSE_QUOTES:
            add_space = False
        elif prev in NO_SPACE_AFTER or prev in OPEN_QUOTES:
            add_space = False
        elif re.fullmatch(r"[\-–/]", tok):
            add_space = False
        else:
            add_space = True

        if add_space:
            append_piece(" ")

        start = current
        append_piece(tok)
        end = current
        spans.append({"token": tok, "start": start, "end": end})
        prev = tok

    return "".join(text_parts), spans


def bio_to_entities(tokens: List[str], tags: List[str]) -> List[Tuple[str, int, int, str]]:
    entities: List[Tuple[str, int, int, str]] = []
    active_type = None
    start_idx = None

    def close_entity(end_idx: int) -> None:
        nonlocal active_type, start_idx
        if active_type is not None and start_idx is not None:
            value = " ".join(tokens[start_idx:end_idx])
            entities.append((active_type, start_idx, end_idx, value))
        active_type = None
        start_idx = None

    for i, tag in enumerate(tags):
        if tag == "O":
            close_entity(i)
            continue

        prefix, ent_type = tag.split("-", 1)
        if prefix == "B" or active_type != ent_type:
            close_entity(i)
            active_type = ent_type
            start_idx = i
        elif prefix == "I" and active_type == ent_type:
            continue

    close_entity(len(tags))
    return entities


def conll_to_gold_json(tokens: List[str], tags: List[str]) -> Dict[str, object]:
    text, spans = detokenize_with_offsets(tokens)
    span_lookup = [(s["start"], s["end"]) for s in spans]
    entities = []
    for ent_type, tok_start, tok_end, _ in bio_to_entities(tokens, tags):
        char_start = span_lookup[tok_start][0]
        char_end = span_lookup[tok_end - 1][1]
        entities.append({
            "type": ent_type,
            "value": text[char_start:char_end],
            "start": int(char_start),
            "end": int(char_end),
        })
    return {"text": text, "entities": entities, "confidence": 1.0}


def find_first_json_block(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(text[start:], start=start):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None
