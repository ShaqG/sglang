#!/usr/bin/env python3
"""Standalone HTTP benchmark for B069 strict per-request SLO cases.

Run against an already running `sglang serve` endpoint. Keeps the same exact
input/output lengths, cached_tokens=0, balanced DP routing, request count
4 x concurrency, and per-request SLO checks as the strict offline cases.
"""

import argparse
import http.client
import json
import math
import queue
import random
import statistics
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CASES = {
    "strict-16k-c3": {"input": 16384, "output": 1024, "concurrency": 3, "tpot_limit_ms": 20.0},
    "strict-64k-c8": {"input": 65536, "output": 1024, "concurrency": 8, "tpot_limit_ms": 50.0},
    "strict-128k-c6": {"input": 131072, "output": 1024, "concurrency": 6, "tpot_limit_ms": 50.0},
}
TTFT_LIMIT_MS = 30000.0


def tokens(seed, length):
    return random.Random(seed).choices(range(256, 100_000), k=length)


def split_base_url(base_url):
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme != "http" or not parsed.hostname or not parsed.port:
        raise ValueError(f"Expected http://HOST:PORT, got {base_url!r}")
    return parsed.hostname, parsed.port


def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    idx = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


def flush_cache(base_url, timeout):
    host, port = split_base_url(base_url)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("POST", "/flush_cache?timeout=20")
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"flush_cache failed: HTTP {resp.status}: {body[:300]!r}")
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and obj.get("success") is False:
                raise RuntimeError(f"flush_cache returned success=false: {body[:300]!r}")
        except json.JSONDecodeError:
            pass
    finally:
        conn.close()



def wait_health(base_url, timeout):
    host, port = split_base_url(base_url)
    deadline = time.time() + timeout
    last_error = None
    while time.time() < deadline:
        conn = http.client.HTTPConnection(host, port, timeout=10)
        try:
            conn.request("GET", "/health")
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                print(f"Server is ready at {base_url}", flush=True)
                return
            last_error = f"HTTP {resp.status}: {body[:120]!r}"
        except Exception as exc:
            last_error = repr(exc)
        finally:
            conn.close()
        time.sleep(2)
    raise RuntimeError(f"Server at {base_url} not ready within {timeout}s: {last_error}")


def warmup(base_url, timeout):
    host, port = split_base_url(base_url)

    def one_rank(rank):
        body = {
            "model": "dsv41",
            "prompt": tokens(20263000 + rank, 4096),
            "max_tokens": 8,
            "temperature": 0,
            "ignore_eos": True,
            "stream": False,
            "routed_dp_rank": rank,
        }
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            conn.request(
                "POST",
                "/v1/completions",
                body=json.dumps(body),
                headers={"Content-Type": "application/json", "Connection": "close"},
            )
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise RuntimeError(
                    f"Warmup rank {rank} failed: HTTP {resp.status}: {raw[:300]!r}"
                )
            usage = json.loads(raw).get("usage") or {}
            counts = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
            if counts != (4096, 8):
                raise RuntimeError(f"Warmup rank {rank} had unexpected usage: {usage}")
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one_rank, range(8)))


def cached_tokens_from_usage(usage):
    details = usage.get("prompt_tokens_details") or {}
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        return int(details["cached_tokens"])
    return int(usage.get("cached_tokens") or 0)


def one_request(base_url, request_id, input_ids, output_len, dp_rank, timeout):
    host, port = split_base_url(base_url)
    body = {
        "model": "dsv41",
        "prompt": input_ids,
        "max_tokens": output_len,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "routed_dp_rank": dp_rank,
    }
    payload = json.dumps(body)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.connect()
        started = time.perf_counter()
        conn.request(
            "POST",
            "/v1/completions",
            body=payload,
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            raw = resp.read()
            raise RuntimeError(
                f"Request {request_id} failed: HTTP {resp.status}: {raw[:500]!r}"
            )
        first_token = None
        finished = None
        usage = None
        finish_reason = None
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            value = line[5:].strip()
            if value == "[DONE]":
                break
            event = json.loads(value)
            now = time.perf_counter()
            event_usage = event.get("usage")
            if event_usage:
                usage = event_usage
                if first_token is None and int(event_usage.get("completion_tokens") or 0) > 0:
                    first_token = now
            choices = event.get("choices") or []
            if choices:
                choice = choices[0]
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
                    finished = now
                elif finished is None:
                    finished = now
                if first_token is None and (choice.get("text") or ""):
                    first_token = now
        if finished is None:
            finished = time.perf_counter()
    finally:
        conn.close()

    if first_token is None:
        raise RuntimeError(f"Request {request_id} produced no output token")
    if usage is None:
        raise RuntimeError(f"Request {request_id} stream had no usage chunk")
    if finish_reason != "length":
        raise RuntimeError(f"Request {request_id} ended with finish_reason={finish_reason!r}")
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    cached_tokens = cached_tokens_from_usage(usage)
    input_len = len(input_ids)
    if (prompt_tokens, completion_tokens, cached_tokens) != (input_len, output_len, 0):
        raise RuntimeError(
            f"Request {request_id} had unexpected usage: "
            f"prompt={prompt_tokens} completion={completion_tokens} cached={cached_tokens}"
        )
    return {
        "request_id": request_id,
        "started_s": started,
        "finished_s": finished,
        "dp_rank": dp_rank,
        "input_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "ttft_ms": 1000.0 * (first_token - started),
        "tpot_ms": 1000.0 * (finished - first_token) / (output_len - 1),
    }


def steady_metrics(records, concurrency):
    events = sorted(
        (record[field], delta)
        for record in records
        for field, delta in (("started_s", 1), ("finished_s", -1))
    )
    active = 0
    arrivals = 0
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


def write_report(results, destination):
    lines = []
    lines.append("HTTP STRICT SLO SUMMARY (B069, 8x Ascend 950DT)")
    lines.append(
        "case                              routing  c   n  TTFTavg(s) TTFTmax(s) "
        "TPOTavg(ms) TPOTmax(ms) out_tok/s out/card  meanSLO  reqSLO  violations"
    )
    for r in results:
        lines.append(
            f"{r['case']:<33s} {r['routing']:<8s} {r['concurrency']:>2d} {r['success']:>3d}"
            f" {r['avg_ttft_ms']/1000:>10.3f} {r['ttft_max_ms']/1000:>10.3f}"
            f" {r['avg_tpot_ms']:>11.2f} {r['tpot_max_ms']:>11.2f}"
            f" {r['output_tok_s']:>9.2f} {r['output_tok_s_per_card_nominal']:>9.2f}"
            f" {str(r['mean_slo_pass']):>8s} {str(r['per_request_slo_pass']):>7s}"
            f" {r['per_request_slo_violations']:>4d}/{r['success']}"
        )
    report = "\n".join(lines) + "\n"
    (destination / "REPORT.txt").write_text(report)
    print("\n" + report, flush=True)


def run_case(base_url, name, input_len, output_len, concurrency, tpot_limit_ms, timeout, destination):
    request_count = 4 * concurrency
    inputs = [tokens(20261209 + i, input_len) for i in range(request_count)]
    pending = queue.Queue()
    for request_id in range(request_count):
        pending.put(request_id)
    assigned = [0] * 8
    active = [0] * 8
    rank_cap = max(1, math.ceil(concurrency / 8))
    lock = threading.Lock()
    records = [None] * request_count

    def pick_rank():
        with lock:
            candidates = [rank for rank in range(8) if active[rank] < rank_cap]
            if not candidates:
                candidates = list(range(8))
            rank = min(candidates, key=lambda item: (assigned[item], active[item], item))
            assigned[rank] += 1
            active[rank] += 1
            return rank

    def worker():
        while True:
            try:
                request_id = pending.get_nowait()
            except queue.Empty:
                return
            rank = pick_rank()
            try:
                records[request_id] = one_request(
                    base_url, request_id, inputs[request_id], output_len, rank, timeout
                )
            finally:
                with lock:
                    active[rank] -= 1

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(worker) for _ in range(concurrency)]
        for future in futures:
            future.result()
    duration = time.perf_counter() - started
    if any(record is None for record in records):
        raise RuntimeError(f"Missing result records for {name}")
    records = sorted(records, key=lambda r: r["request_id"])

    ttft_values = [r["ttft_ms"] for r in records]
    tpot_values = [r["tpot_ms"] for r in records]
    e2e_values = [r["finished_s"] - r["started_s"] for r in records]
    ttft_violations = sum(v >= TTFT_LIMIT_MS for v in ttft_values)
    tpot_violations = sum(v >= tpot_limit_ms for v in tpot_values)
    per_request_violations = sum(
        r["ttft_ms"] >= TTFT_LIMIT_MS or r["tpot_ms"] >= tpot_limit_ms for r in records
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
        "routing": "balanced",
        "duration_s": duration,
        "avg_ttft_ms": statistics.mean(ttft_values),
        "avg_tpot_ms": statistics.mean(tpot_values),
        "ttft_max_ms": max(ttft_values),
        "tpot_max_ms": max(tpot_values),
        "e2e_avg_s": statistics.mean(e2e_values),
        "e2e_p50_s": percentile(e2e_values, 0.50),
        "e2e_max_s": max(e2e_values),
        "ttft_violations": ttft_violations,
        "tpot_violations": tpot_violations,
        "per_request_slo_violations": per_request_violations,
        "mean_slo_pass": statistics.mean(ttft_values) < TTFT_LIMIT_MS
        and statistics.mean(tpot_values) < tpot_limit_ms,
        "per_request_slo_pass": per_request_violations == 0,
        "output_tok_s": output_tok_s,
        "output_tok_s_per_card_nominal": output_tok_s / 8.0,
        "output_tok_s_per_rank_min": min(r["output_tok_s_contribution"] for r in rank_stats),
        "output_tok_s_per_rank_max": max(r["output_tok_s_contribution"] for r in rank_stats),
        "total_tok_s": total_tok_s,
        "rank_request_counts": {str(r["dp_rank"]): r["requests"] for r in rank_stats},
    }
    row.update(steady_metrics(records, concurrency))

    label = f"{input_len}-{output_len}-c{concurrency}-balanced"
    with (destination / f"{label}-details.json").open("w") as stream:
        json.dump(records, stream)
    with (destination / f"{label}-rank-stats.json").open("w") as stream:
        json.dump(rank_stats, stream, indent=2)
    with (destination / f"{label}-summary.json").open("w") as stream:
        json.dump({**row, "rank_stats": rank_stats}, stream, indent=2)
    with (destination / "results.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    print(f"HTTP strict result {name}", flush=True)
    print(json.dumps(row, indent=2), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:39088")
    parser.add_argument("--case", action="append", choices=sorted(CASES), default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--skip-flush", action="store_true")
    args = parser.parse_args()

    destination = args.output_dir
    destination.mkdir(parents=True, exist_ok=True)
    selected = args.case or list(CASES)
    if not args.skip_warmup:
        wait_health(args.base_url, args.timeout)
        warmup(args.base_url, args.timeout)
    results = []
    for name in selected:
        cfg = CASES[name]
        if not args.skip_flush:
            flush_cache(args.base_url, args.timeout)
        print(
            f"Starting {name}: input={cfg['input']} output={cfg['output']} "
            f"concurrency={cfg['concurrency']} tpot_limit_ms={cfg['tpot_limit_ms']}",
            flush=True,
        )
        results.append(
            run_case(
                args.base_url,
                name,
                cfg["input"],
                cfg["output"],
                cfg["concurrency"],
                cfg["tpot_limit_ms"],
                args.timeout,
                destination,
            )
        )
    write_report(results, destination)
    print(
        "STRICT SLO "
        + ("PASS" if all(r["per_request_slo_pass"] for r in results) else "FAIL"),
        flush=True,
    )


if __name__ == "__main__":
    main()
