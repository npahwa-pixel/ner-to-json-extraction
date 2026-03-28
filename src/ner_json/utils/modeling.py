from __future__ import annotations

from typing import Any, Iterable, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_lora_or_base(model_path: str, base_model: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained(model_path if base_model is None else base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    if base_model is None:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
    else:
        base = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype)
        model = PeftModel.from_pretrained(base, model_path)

    if torch.backends.mps.is_available():
        model = model.to("mps")
    elif torch.cuda.is_available():
        model = model.to("cuda")
    else:
        model = model.to("cpu")

    model.eval()
    return model, tokenizer


def _getattr_chain(obj: Any, path: str):
    cur = obj
    for part in path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def get_transformer_blocks(model) -> Iterable[Any]:
    """
    Return the main transformer block list for common Hugging Face causal LMs,
    including PEFT-wrapped Qwen/LLaMA-style models.
    """

    candidate_paths = [
        # PEFT-wrapped Qwen / LLaMA style
        "base_model.model.model.layers",
        "base_model.model.layers",
        "base_model.model.transformer.h",
        # plain Qwen / LLaMA style
        "model.layers",
        "model.model.layers",
        "transformer.h",
        # some nested variants
        "language_model.model.layers",
        "language_model.transformer.h",
    ]

    for path in candidate_paths:
        blocks = _getattr_chain(model, path)
        if blocks is not None:
            try:
                len(blocks)
                return blocks
            except Exception:
                pass

    # fallback: search for a ModuleList that looks like transformer layers
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) > 0:
            first = module[0]
            cls_name = first.__class__.__name__.lower()
            if any(k in cls_name for k in ["decoderlayer", "qwendecoderlayer", "llamadecoderlayer", "block"]):
                return module

    raise ValueError("Could not locate transformer blocks on this model architecture")
