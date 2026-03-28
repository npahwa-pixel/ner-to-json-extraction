from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch

from ner_json.utils.io import read_jsonl


class JsonExtractionDataset(torch.utils.data.Dataset):
    def __init__(self, path: str):
        self.rows = list(read_jsonl(path))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return self.rows[idx]


@dataclass
class CompletionOnlyCollator:
    tokenizer: Any
    max_length: int = 768

    def __call__(self, features: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        input_ids_list = []
        attention_masks = []
        labels_list = []

        for row in features:
            prompt = str(row["prompt"])
            target = str(row["target"])
            eos = self.tokenizer.eos_token or ""
            full = prompt + target + eos

            full_enc = self.tokenizer(
                full,
                truncation=True,
                max_length=self.max_length,
                add_special_tokens=True,
            )
            prompt_enc = self.tokenizer(
                prompt,
                truncation=True,
                max_length=self.max_length,
                add_special_tokens=True,
            )

            input_ids = full_enc["input_ids"]
            attention_mask = full_enc["attention_mask"]

            prompt_len = min(len(prompt_enc["input_ids"]), len(input_ids))
            labels = [-100] * prompt_len + input_ids[prompt_len:]
            labels = labels[: len(input_ids)]

            input_ids_list.append(torch.tensor(input_ids, dtype=torch.long))
            attention_masks.append(torch.tensor(attention_mask, dtype=torch.long))
            labels_list.append(torch.tensor(labels, dtype=torch.long))

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is None:
            pad_token_id = 0

        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids_list,
            batch_first=True,
            padding_value=pad_token_id,
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            attention_masks,
            batch_first=True,
            padding_value=0,
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels_list,
            batch_first=True,
            padding_value=-100,
        )
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
