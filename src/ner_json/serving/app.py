from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel

from ner_json.inference.common import safe_json_loads
from ner_json.schema import ExtractionOutput
from ner_json.training.prompting import build_prompt
from ner_json.utils.modeling import load_lora_or_base


MODEL_PATH = os.getenv("NER_JSON_MODEL_PATH", "outputs/base_lora")
BASE_MODEL = os.getenv("NER_JSON_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

app = FastAPI(title="NER JSON Extraction Service")


class ExtractionRequest(BaseModel):
    text: str


@lru_cache(maxsize=1)
def get_model():
    return load_lora_or_base(MODEL_PATH, BASE_MODEL)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract")
def extract(req: ExtractionRequest):
    model, tokenizer = get_model()
    prompt = build_prompt(req.text)
    import torch
    enc = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    pred_text = tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    payload = safe_json_loads(pred_text) or {"entities": [], "confidence": 0.0}
    return {"prediction": payload, "raw": pred_text}
