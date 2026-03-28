from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional

import torch

from ner_json.schema import validate_extraction
from ner_json.utils.text import find_first_json_block


def safe_json_loads(text: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(text)
    except Exception:
        block = find_first_json_block(text)
        if not block:
            return None
        try:
            return json.loads(block)
        except Exception:
            return None


def generation_confidence_from_scores(scores: List[torch.Tensor], sequences: torch.Tensor, prompt_len: int) -> float:
    if not scores:
        return 0.0
    chosen_probs = []
    generated_ids = sequences[0, prompt_len:]
    for step, logits in enumerate(scores[: len(generated_ids)]):
        probs = torch.softmax(logits[0], dim=-1)
        token_id = generated_ids[step].item()
        chosen_probs.append(float(probs[token_id].item()))
    if not chosen_probs:
        return 0.0
    return max(0.0, min(1.0, float(sum(chosen_probs) / len(chosen_probs))))
