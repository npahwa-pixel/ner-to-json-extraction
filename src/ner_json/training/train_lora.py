from __future__ import annotations

import argparse
import inspect
import json
import os
import random
from typing import Dict, List, Optional

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from ner_json.training.dataset import CompletionOnlyCollator, JsonExtractionDataset


def parse_layers(value: Optional[str]) -> Optional[List[int]]:
    if value in (None, "", "null"):
        return None
    if value.strip().startswith("["):
        return list(json.loads(value))
    return [int(x) for x in value.split(",") if x.strip()]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_training_args(args: argparse.Namespace) -> TrainingArguments:
    sig = inspect.signature(TrainingArguments.__init__)
    params = sig.parameters

    kwargs: Dict[str, object] = {
        "output_dir": args.output_dir,
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "logging_steps": 10,
        "report_to": "none",
        "remove_unused_columns": False,
        "load_best_model_at_end": False,
        "save_strategy": "epoch",
        "optim": "adamw_torch",
    }

    if "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = "epoch"
    elif "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"

    if "bf16" in params:
        kwargs["bf16"] = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    if "fp16" in params:
        kwargs["fp16"] = bool(torch.cuda.is_available() and not torch.cuda.is_bf16_supported())
    if "use_mps_device" in params:
        kwargs["use_mps_device"] = bool(torch.backends.mps.is_available())
    if "dataloader_pin_memory" in params:
        kwargs["dataloader_pin_memory"] = False

    return TrainingArguments(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--validation_file", required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_length", type=int, default=768)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    parser.add_argument("--layers_to_transform", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=dtype,
    )

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
        layers_to_transform=parse_layers(args.layers_to_transform),
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    train_ds = JsonExtractionDataset(args.train_file)
    val_ds = JsonExtractionDataset(args.validation_file)
    collator = CompletionOnlyCollator(tokenizer=tokenizer, max_length=args.max_length)

    training_args = build_training_args(args)

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    trainer_sig = inspect.signature(Trainer.__init__)
    trainer_params = trainer_sig.parameters

    # Newer Transformers uses processing_class instead of tokenizer
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    trainer.train()

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    trainer.save_state()

    print(f"Saved adapter and tokenizer to: {args.output_dir}")


if __name__ == "__main__":
    main()
