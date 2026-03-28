from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    k = (len(values) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(values) - 1)
    if f == c:
        return values[f]
    return values[f] + (values[c] - values[f]) * (k - f)


async def single_call(client: httpx.AsyncClient, url: str, text: str):
    t0 = time.perf_counter()
    try:
        resp = await client.post(url, json={"text": text})
        resp.raise_for_status()
        _ = resp.json()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {"ok": True, "latency_ms": latency_ms}
    except Exception as e:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {"ok": False, "latency_ms": latency_ms, "error": type(e).__name__}


async def run_level(url: str, texts: list[str], concurrency: int, timeout_s: float):
    limits = httpx.Limits(max_keepalive_connections=concurrency, max_connections=concurrency)
    timeout = httpx.Timeout(timeout_s)
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        async def guarded(text):
            async with sem:
                return await single_call(client, url, text)

        t0 = time.perf_counter()
        results = await asyncio.gather(*[guarded(t) for t in texts])
        total_s = time.perf_counter() - t0

    return results, total_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--input_file", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--levels", nargs="+", type=int, required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--timeout_s", type=float, default=120.0)
    args = ap.parse_args()

    rows = []
    with open(args.input_file) as f:
        for i, line in enumerate(f):
            if i >= args.limit:
                break
            row = json.loads(line)
            text = row.get("text") or row.get("input") or row.get("sentence") or row.get("raw_text")
            if text is None and "prompt" in row:
                text = row["prompt"]
            rows.append(text)

    out = {}

    for level in args.levels:
        print(f"Running concurrency={level} on {len(rows)} requests with timeout={args.timeout_s}s")
        results, total_s = asyncio.run(run_level(args.url, rows, level, args.timeout_s))

        oks = [r for r in results if r["ok"]]
        errs = [r for r in results if not r["ok"]]
        latencies = [r["latency_ms"] for r in oks]

        out[str(level)] = {
            "completed_requests": len(oks),
            "failed_requests": len(errs),
            "failure_types": sorted({e["error"] for e in errs}),
            "avg_latency_ms": statistics.mean(latencies) if latencies else None,
            "p50_latency_ms": percentile(latencies, 50),
            "p95_latency_ms": percentile(latencies, 95),
            "p99_latency_ms": percentile(latencies, 99),
            "throughput_rps": (len(oks) / total_s) if total_s > 0 else None,
            "total_elapsed_s": total_s,
        }

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_file, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Saved results to {args.output_file}")


if __name__ == "__main__":
    main()
