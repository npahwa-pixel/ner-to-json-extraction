from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activation_file", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    data = torch.load(args.activation_file, map_location="cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for layer_str in sorted(set(data["strict"].keys()) & set(data["loose"].keys())):
        strict_mean = data["strict"][layer_str].mean(dim=0)
        loose_mean = data["loose"][layer_str].mean(dim=0)
        vector = strict_mean - loose_mean
        torch.save(vector, out_dir / f"layer_{layer_str}_vector.pt")
        summary[str(layer_str)] = {
            "strict_count": int(data["strict"][layer_str].shape[0]),
            "loose_count": int(data["loose"][layer_str].shape[0]),
            "norm": float(vector.norm().item()),
        }
    import json
    with open(out_dir / "vector_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
