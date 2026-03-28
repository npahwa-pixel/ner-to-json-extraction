from __future__ import annotations

import argparse
import statistics

from ner_json.utils.io import dump_json, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_file", default=None)
    parser.add_argument("--mode", choices=["unconstrained", "outlines", "guidance"], default=None)
    parser.add_argument("--output_file", default=None)
    # passthrough mode to auto-run generation via subprocess if pred_file is not provided
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--base_model", default=None)
    parser.add_argument("--input_file", default=None)
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()

    pred_file = args.pred_file
    if pred_file is None:
        import subprocess, sys, tempfile, os
        fd, pred_file = tempfile.mkstemp(suffix=f"_{args.mode}.jsonl")
        os.close(fd)
        if args.mode == "unconstrained":
            cmd = [sys.executable, "-m", "ner_json.inference.generate", "--model_path", args.model_path, "--input_file", args.input_file, "--output_file", pred_file, "--limit", str(args.limit)]
            if args.base_model:
                cmd.extend(["--base_model", args.base_model])
        elif args.mode == "outlines":
            cmd = [sys.executable, "-m", "ner_json.inference.generate_outlines", "--model_path", args.model_path, "--input_file", args.input_file, "--output_file", pred_file, "--limit", str(args.limit)]
        else:
            cmd = [sys.executable, "-m", "ner_json.inference.generate_guidance", "--model_path", args.model_path, "--input_file", args.input_file, "--output_file", pred_file, "--limit", str(args.limit)]
        subprocess.run(cmd, check=True)

    rows = list(read_jsonl(pred_file))
    latencies = [float(r["latency_ms"]) for r in rows]
    result = {
        "count": len(latencies),
        "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
        "p50_latency_ms": statistics.median(latencies) if latencies else 0.0,
        "p95_latency_ms": statistics.quantiles(latencies, n=100)[94] if len(latencies) >= 20 else 0.0,
        "p99_latency_ms": statistics.quantiles(latencies, n=100)[98] if len(latencies) >= 100 else 0.0,
    }
    if args.output_file:
        dump_json(args.output_file, result)
    else:
        import json
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
