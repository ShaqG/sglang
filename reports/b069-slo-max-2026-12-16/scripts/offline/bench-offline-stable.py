"""Exact-length, in-process SGLang Engine throughput without HTTP."""

import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

from sglang.srt.entrypoints.engine import Engine
from sglang.srt.server_args import ServerArgs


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


async def run_case(engine, input_len, output_len, concurrency, destination):
    request_count = 4 * concurrency
    inputs = [tokens(20261209 + i, input_len) for i in range(request_count)]
    sampling = {"temperature": 0, "max_new_tokens": output_len, "ignore_eos": True}

    async def lane(lane_id):
        records = []
        for request_id in range(lane_id, request_count, concurrency):
            started = time.perf_counter()
            response = await engine.async_generate(
                input_ids=inputs[request_id],
                sampling_params=sampling,
                stream=True,
                routed_dp_rank=lane_id % 8,
            )
            first_token = None
            async for packet in response:
                info = packet["meta_info"]
                finished = time.perf_counter()
                if first_token is None and info["completion_tokens"] > 0:
                    first_token = finished
            counts = (info["prompt_tokens"], info["completion_tokens"], info["cached_tokens"])
            if first_token is None or counts != (input_len, output_len, 0):
                raise ValueError(f"Request {request_id} had unexpected token counts {counts}")
            if info["finish_reason"]["type"] != "length":
                raise ValueError(f"Request {request_id} ended with {info['finish_reason']}")
            records.append(
                {
                    "request_id": request_id,
                    "started_s": started,
                    "finished_s": finished,
                    "dp_rank": lane_id % 8,
                    "input_tokens": counts[0],
                    "output_tokens": counts[1],
                    "cached_tokens": counts[2],
                    "ttft_ms": 1000 * (first_token - started),
                    "tpot_ms": 1000 * (finished - first_token) / (output_len - 1),
                }
            )
        return records

    started = time.perf_counter()
    lane_records = await asyncio.gather(*(lane(i) for i in range(concurrency)))
    duration = time.perf_counter() - started
    records = sorted((r for lane_result in lane_records for r in lane_result), key=lambda r: r["request_id"])
    assert len(records) == request_count
    output_tokens = sum(record["output_tokens"] for record in records)
    input_tokens = sum(record["input_tokens"] for record in records)
    row = {
        "input": input_len,
        "output": output_len,
        "concurrency": concurrency,
        "success": len(records),
        "duration_s": duration,
        "avg_ttft_ms": statistics.mean(r["ttft_ms"] for r in records),
        "avg_tpot_ms": statistics.mean(r["tpot_ms"] for r in records),
        "output_tok_s": output_tokens / duration,
        "total_tok_s": (input_tokens + output_tokens) / duration,
    }
    row.update(steady_metrics(records, concurrency))
    label = f"{input_len}-{output_len}-c{concurrency}"
    with (destination / f"{label}-details.json").open("w") as stream:
        json.dump(records, stream)
    with (destination / "results.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    print(f"Offline Engine result {label}", flush=True)
    print(json.dumps(row, indent=2), flush=True)
    return row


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ServerArgs.add_cli_args(parser)
    parser.add_argument("--offline-output-dir", type=Path, required=True)
    parser.add_argument("--offline-workload", action="append", type=int, nargs=3, required=True)
    args = parser.parse_args()
    destination = args.offline_output_dir
    destination.mkdir()
    engine = Engine(server_args=ServerArgs.from_cli_args(args))
    try:
        engine.loop.run_until_complete(warmup(engine))
        for input_len, output_len, concurrency in args.offline_workload:
            print(f"Offline Engine workload {input_len}+{output_len} c{concurrency}", flush=True)
            assert engine.flush_cache().success
            engine.loop.run_until_complete(run_case(engine, input_len, output_len, concurrency, destination))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
