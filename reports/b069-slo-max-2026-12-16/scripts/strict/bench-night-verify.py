"""Night verification: legacy repeatability, balanced DP routing, and strict-SLO cases."""

import argparse
import asyncio
import json
import math
import random
import statistics
import time
from pathlib import Path

from sglang.srt.entrypoints.engine import Engine
from sglang.srt.server_args import ServerArgs


CASES = [
    # Exact repeat of the three selected cases, preserving the original lane-based DP mapping.
    ("legacy-repeat-16k-c12", 16384, 1024, 12, "legacy"),
    ("legacy-repeat-64k-c25", 65536, 1024, 25, "legacy"),
    ("legacy-repeat-128k-c8", 131072, 1024, 8, "legacy"),
    # Same concurrency, but balance total requests / concurrent load across DP ranks.
    ("balanced-16k-c12", 16384, 1024, 12, "balanced"),
    ("balanced-64k-c25", 65536, 1024, 25, "balanced"),
    ("balanced-128k-c8", 131072, 1024, 8, "balanced"),
    # Strict per-request SLO checks (TTFT < 30s and TPOT < 20/50ms for every request).
    ("strict-16k-c2", 16384, 1024, 2, "balanced"),
    ("strict-16k-c3", 16384, 1024, 3, "balanced"),
    ("strict-16k-c4", 16384, 1024, 4, "balanced"),
    ("strict-64k-c8", 65536, 1024, 8, "balanced"),
    ("strict-128k-c6", 131072, 1024, 6, "balanced"),
]


def tokens(seed, length):
    return random.Random(seed).choices(range(256, 100_000), k=length)


async def warmup(engine):
    sampling = {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True}
    outputs = await asyncio.gather(
        *(
            engine.async_generate(
                input_ids=tokens(20263000 + rank, 4096),
                sampling_params=sampling,
                routed_dp_rank=rank,
            )
            for rank in range(8)
        )
    )
    for result in outputs:
        info = result["meta_info"]
        assert (info["prompt_tokens"], info["completion_tokens"]) == (4096, 8)


def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    idx = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


async def one_request(engine, request_id, input_ids, sampling, input_len, output_len, dp_rank):
    started = time.perf_counter()
    response = await engine.async_generate(
        input_ids=input_ids,
        sampling_params=sampling,
        stream=True,
        routed_dp_rank=dp_rank,
    )
    first_token = None
    finished = None
    info = None
    async for packet in response:
        info = packet["meta_info"]
        now = time.perf_counter()
        if first_token is None and info["completion_tokens"] > 0:
            first_token = now
        finished = now
    if first_token is None or finished is None or info is None:
        raise ValueError(f"Request {request_id} produced no completion on DP rank {dp_rank}")
    counts = (info["prompt_tokens"], info["completion_tokens"], info["cached_tokens"])
    if counts != (input_len, output_len, 0):
        raise ValueError(f"Request {request_id} had unexpected token counts {counts}")
    if info["finish_reason"]["type"] != "length":
        raise ValueError(f"Request {request_id} ended with {info['finish_reason']}")
    return {
        "request_id": request_id,
        "started_s": started,
        "first_token_s": first_token,
        "finished_s": finished,
        "dp_rank": dp_rank,
        "input_tokens": counts[0],
        "output_tokens": counts[1],
        "cached_tokens": counts[2],
        "ttft_ms": 1000.0 * (first_token - started),
        "tpot_ms": 1000.0 * (finished - first_token) / (output_len - 1),
    }


async def run_legacy(engine, input_ids_list, sampling, input_len, output_len, concurrency):
    request_count = len(input_ids_list)
    results = [None] * request_count

    async def lane(lane_id):
        for request_id in range(lane_id, request_count, concurrency):
            results[request_id] = await one_request(
                engine,
                request_id,
                input_ids_list[request_id],
                sampling,
                input_len,
                output_len,
                lane_id % 8,
            )

    started = time.perf_counter()
    await asyncio.gather(*(lane(i) for i in range(concurrency)))
    return results, time.perf_counter() - started


async def run_balanced(engine, input_ids_list, sampling, input_len, output_len, concurrency):
    request_count = len(input_ids_list)
    queue = asyncio.Queue()
    for request_id in range(request_count):
        queue.put_nowait(request_id)
    assigned = [0] * 8
    active = [0] * 8
    rank_cap = max(1, math.ceil(concurrency / 8))
    results = [None] * request_count

    def pick_rank():
        candidates = [rank for rank in range(8) if active[rank] < rank_cap]
        if not candidates:
            candidates = list(range(8))
        rank = min(candidates, key=lambda item: (assigned[item], active[item], item))
        assigned[rank] += 1
        active[rank] += 1
        return rank

    async def worker():
        while True:
            try:
                request_id = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            dp_rank = pick_rank()
            try:
                results[request_id] = await one_request(
                    engine,
                    request_id,
                    input_ids_list[request_id],
                    sampling,
                    input_len,
                    output_len,
                    dp_rank,
                )
            finally:
                active[dp_rank] -= 1

    started = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(min(concurrency, request_count))))
    return results, time.perf_counter() - started


def steady_metrics(records, concurrency):
    events = sorted(
        (record[field], delta)
        for record in records
        for field, delta in (("started_s", 1), ("finished_s", -1))
    )
    active, arrivals = 0, 0
    start = end = None
    for stamp, delta in events:
        active += delta
        if active == concurrency:
            if delta == 1:
                arrivals += 1
                if arrivals == 2:
                    start = stamp
            end = stamp
    if start is None or end is None or start >= end:
        raise ValueError("No stable full-concurrency interval in the request trace")
    rows = [r for r in records if start <= r["started_s"] <= end]
    return {
        "stable_requests": len(rows),
        "stable_duration_s": end - start,
        "stable_output_tok_s": sum(r["output_tokens"] for r in rows) / (end - start),
        "stable_avg_tpot_ms": statistics.mean(r["tpot_ms"] for r in rows),
        "stable_avg_ttft_ms": statistics.mean(r["ttft_ms"] for r in rows),
    }


def strip_internal(records):
    return [
        {k: v for k, v in row.items() if k not in ("first_token_s",)}
        for row in records
    ]


async def run_case(engine, name, input_len, output_len, concurrency, routing, destination):
    request_count = 4 * concurrency
    inputs = [tokens(20261209 + i, input_len) for i in range(request_count)]
    sampling = {"temperature": 0, "max_new_tokens": output_len, "ignore_eos": True}
    if routing == "legacy":
        records, duration = await run_legacy(
            engine, inputs, sampling, input_len, output_len, concurrency
        )
    elif routing == "balanced":
        records, duration = await run_balanced(
            engine, inputs, sampling, input_len, output_len, concurrency
        )
    else:
        raise ValueError(f"Unknown routing mode: {routing}")

    records = sorted(records, key=lambda r: r["request_id"])
    assert len(records) == request_count
    tpot_limit = 20.0 if input_len <= 16384 else 50.0
    ttft_limit = 30000.0
    ttft_values = [r["ttft_ms"] for r in records]
    tpot_values = [r["tpot_ms"] for r in records]
    e2e_values = [r["finished_s"] - r["started_s"] for r in records]
    ttft_violations = sum(v >= ttft_limit for v in ttft_values)
    tpot_violations = sum(v >= tpot_limit for v in tpot_values)
    per_request_violations = sum(
        r["ttft_ms"] >= ttft_limit or r["tpot_ms"] >= tpot_limit for r in records
    )
    total_output = sum(r["output_tokens"] for r in records)
    total_input = sum(r["input_tokens"] for r in records)
    output_tok_s = total_output / duration
    total_tok_s = (total_input + total_output) / duration

    rank_stats = []
    for rank in range(8):
        rows = [r for r in records if r["dp_rank"] == rank]
        out_tokens = sum(r["output_tokens"] for r in rows)
        span = (
            max(r["finished_s"] for r in rows) - min(r["started_s"] for r in rows)
            if rows
            else 0.0
        )
        rank_stats.append(
            {
                "dp_rank": rank,
                "requests": len(rows),
                "output_tokens": out_tokens,
                "active_span_s": span,
                "output_tok_s_during_span": out_tokens / span if span > 0 else 0.0,
                "output_tok_s_contribution": out_tokens / duration,
                "ttft_avg_ms": statistics.mean(r["ttft_ms"] for r in rows) if rows else None,
                "tpot_avg_ms": statistics.mean(r["tpot_ms"] for r in rows) if rows else None,
                "tpot_max_ms": max(r["tpot_ms"] for r in rows) if rows else None,
            }
        )

    row = {
        "case": name,
        "input": input_len,
        "output": output_len,
        "concurrency": concurrency,
        "requests": request_count,
        "success": len(records),
        "routing": routing,
        "duration_s": duration,
        "avg_ttft_ms": statistics.mean(ttft_values),
        "avg_tpot_ms": statistics.mean(tpot_values),
        "ttft_p95_ms": percentile(ttft_values, 0.95),
        "ttft_max_ms": max(ttft_values),
        "tpot_p95_ms": percentile(tpot_values, 0.95),
        "tpot_max_ms": max(tpot_values),
        "e2e_avg_s": statistics.mean(e2e_values),
        "e2e_p50_s": percentile(e2e_values, 0.50),
        "e2e_max_s": max(e2e_values),
        "ttft_violations": ttft_violations,
        "tpot_violations": tpot_violations,
        "per_request_slo_violations": per_request_violations,
        "mean_slo_pass": statistics.mean(ttft_values) < ttft_limit
        and statistics.mean(tpot_values) < tpot_limit,
        "per_request_slo_pass": per_request_violations == 0,
        "output_tok_s": output_tok_s,
        "output_tok_s_per_card_nominal": output_tok_s / 8.0,
        "output_tok_s_per_rank_min": min(r["output_tok_s_contribution"] for r in rank_stats),
        "output_tok_s_per_rank_max": max(r["output_tok_s_contribution"] for r in rank_stats),
        "total_tok_s": total_tok_s,
        "rank_request_counts": {str(r["dp_rank"]): r["requests"] for r in rank_stats},
    }
    row.update(steady_metrics(records, concurrency))

    label = f"{input_len}-{output_len}-c{concurrency}-{routing}"
    with (destination / f"{label}-details.json").open("w") as stream:
        json.dump(strip_internal(records), stream)
    with (destination / f"{label}-rank-stats.json").open("w") as stream:
        json.dump(rank_stats, stream, indent=2)
    with (destination / f"{label}-summary.json").open("w") as stream:
        json.dump({**row, "rank_stats": rank_stats}, stream, indent=2)
    with (destination / "results.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    print(f"Night verify result {name}", flush=True)
    print(json.dumps(row, indent=2), flush=True)
    return row


def write_report(results, destination):
    lines = []
    lines.append("NIGHT VERIFY SUMMARY (B069, 8x Ascend 950DT)")
    lines.append("case                              routing  c   n  TTFTavg(s) TTFTmax(s) TPOTavg(ms) TPOTmax(ms) out_tok/s out/card  meanSLO  reqSLO  violations")
    for r in results:
        lines.append(
            f"{r['case']:<33s} {r['routing']:<8s} {r['concurrency']:>2d} {r['success']:>3d}"
            f" {r['avg_ttft_ms']/1000:>10.3f} {r['ttft_max_ms']/1000:>10.3f}"
            f" {r['avg_tpot_ms']:>11.2f} {r['tpot_max_ms']:>11.2f}"
            f" {r['output_tok_s']:>9.2f} {r['output_tok_s_per_card_nominal']:>9.2f}"
            f" {str(r['mean_slo_pass']):>8s} {str(r['per_request_slo_pass']):>7s} {r['per_request_slo_violations']:>4d}/{r['success']}"
        )
    report = "\n".join(lines) + "\n"
    (destination / "REPORT.txt").write_text(report)
    print("\n" + report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ServerArgs.add_cli_args(parser)
    parser.add_argument("--offline-output-dir", type=Path, required=True)
    parser.add_argument("--only-cases", nargs="+", default=None)
    args = parser.parse_args()
    destination = args.offline_output_dir
    destination.mkdir(parents=True, exist_ok=True)
    engine = Engine(server_args=ServerArgs.from_cli_args(args))
    results = []
    try:
        engine.loop.run_until_complete(warmup(engine))
        for name, input_len, output_len, concurrency, routing in CASES:
            if args.only_cases and name not in args.only_cases:
                continue
            print(f"Starting {name}: {input_len}+{output_len} c{concurrency} routing={routing}", flush=True)
            assert engine.flush_cache().success
            result = engine.loop.run_until_complete(
                run_case(
                    engine,
                    name,
                    input_len,
                    output_len,
                    concurrency,
                    routing,
                    destination,
                )
            )
            results.append(result)
    finally:
        engine.shutdown()
    write_report(results, destination)


if __name__ == "__main__":
    main()
