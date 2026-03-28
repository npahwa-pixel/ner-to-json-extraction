from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from ner_json.utils.io import load_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--critical_layers_file", required=True)
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--validation_file", required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--output_root", required=True)
    args = parser.parse_args()

    critical = load_json(args.critical_layers_file)
    all_layers = sorted({layer for layers in critical.values() for layer in layers})
    variants = {
        "union": all_layers,
    }
    for entity_type, layers in critical.items():
        variants[entity_type.lower()] = sorted(set(layers))

    os.makedirs(args.output_root, exist_ok=True)
    for name, layers in variants.items():
        if not layers:
            continue
        out_dir = str(Path(args.output_root) / name)
        cmd = [
            sys.executable,
            "-m",
            "ner_json.training.train_lora",
            "--train_file", args.train_file,
            "--validation_file", args.validation_file,
            "--model_name", args.model_name,
            "--output_dir", out_dir,
            "--layers_to_transform", json.dumps(layers),
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
