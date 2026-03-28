from __future__ import annotations

import json
from typing import Dict

SYSTEM_INSTRUCTION = (
    "Extract named entities from the text. "
    "Return strict JSON only. "
    "Allowed entity types: PER, ORG, LOC, MISC. "
    "Use character offsets with start inclusive and end exclusive. "
    "Do not add any explanation."
)

SCHEMA_TEXT = json.dumps(
    {
        "entities": [
            {"type": "PER|ORG|LOC|MISC", "value": "string", "start": 0, "end": 0}
        ],
        "confidence": 0.0,
    },
    ensure_ascii=False,
)

def build_prompt(text: str) -> str:
    return (
        f"{SYSTEM_INSTRUCTION}\n"
        f"Schema:\n{SCHEMA_TEXT}\n"
        f"Text:\n{text}\n"
        f"JSON:\n"
    )

def render_example(text: str, target_json: str) -> Dict[str, str]:
    return {"prompt": build_prompt(text), "target": target_json}
