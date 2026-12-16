import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

from token_workload import tokens


parser = argparse.ArgumentParser()
parser.add_argument("base_url")
parser.add_argument("input_len", type=int)
parser.add_argument("output_len", type=int)
parser.add_argument("hit_pct", type=int)
parser.add_argument("--prime", action="store_true")
parser.add_argument("--keep-prefix-cache", action="store_true")
args = parser.parse_args()


def request(path, body=None, method=None):
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"} if data else {}
    timeout = int(os.getenv("BENCH_WARMUP_TIMEOUT", "1800"))
    with urlopen(Request(args.base_url + path, data, headers, method=method), timeout=timeout) as response:
        return json.load(response) if not path.startswith("/flush_cache") else response.read()


info = request("/server_info")
states = info.get("internal_states", [])
if len(states) != 8:
    raise RuntimeError(f"Expected eight attention DP states, got {len(states)}")
limits = [state.get("max_req_len", info.get("max_req_len")) for state in states]
if any(limit is None for limit in limits):
    total = info.get("max_req_len") or info.get("max_total_num_tokens")
    context = info.get("context_length")
    if context is None:
        context = next(
            (
                model.get("max_model_len")
                for model in request("/v1/models")["data"]
                if model["id"] == "dsv41"
            ),
            None,
        )
    if not isinstance(total, int) or not isinstance(context, int):
        raise RuntimeError("Missing live request length limit in /server_info or /v1/models")
    limits = [min(total, context)] * len(states)
input_limits = [state.get("max_req_input_len", info.get("max_req_input_len", min(limits))) for state in states]
max_input = min(min(limits) - args.output_len, *input_limits)
input_len = args.input_len or max_input
if not 0 < input_len <= max_input:
    raise RuntimeError(f"{input_len} input + {args.output_len} output exceeds live request limit")
prefix_len = input_len * args.hit_pct // (100 * 128) * 128

if not args.keep_prefix_cache:
    request("/flush_cache?timeout=20", method="POST")
if args.prime:
    def prime_rank(rank):
        return request(
            "/v1/completions",
            {
                "model": "dsv41",
                "prompt": tokens(20263000 + rank, input_len),
                "max_tokens": args.output_len,
                "temperature": 0,
                "ignore_eos": True,
                "routed_dp_rank": rank,
            },
        )["usage"]

    with ThreadPoolExecutor(max_workers=len(states)) as pool:
        for rank, usage in enumerate(pool.map(prime_rank, range(len(states)))):
            if (usage["prompt_tokens"], usage["completion_tokens"]) != (input_len, args.output_len):
                raise RuntimeError(f"Unexpected warmup usage on DP rank {rank}: {usage}")
    print(f"Operator warmup completed on {len(states)} ranks")
    raise SystemExit(0)

if prefix_len:
    prefix = tokens(20261208, prefix_len)

    def warm_rank(rank, warmed_prefix, suffix_len):
        return request(
            "/v1/completions",
            {
                "model": "dsv41",
                "prompt": prefix[:warmed_prefix] + tokens(20262000 + rank + suffix_len - 128, suffix_len),
                "max_tokens": 1,
                "temperature": 0,
                "routed_dp_rank": rank,
            },
        )["usage"]["prompt_tokens"]

    step = int(os.getenv("WARM_PREFIX_STEP", prefix_len))
    shapes = [(size, 128) for size in range(step, prefix_len, step)] + [(prefix_len, 128)]
    if os.getenv("WARM_HOT_SUFFIX") == "1":
        shapes.append((prefix_len, input_len - prefix_len))
    with ThreadPoolExecutor(max_workers=len(states)) as pool:
        for warmed_prefix, suffix_len in shapes:
            usages = pool.map(
                warm_rank, range(len(states)), [warmed_prefix] * len(states), [suffix_len] * len(states)
            )
            for rank, actual in enumerate(usages):
                if actual != warmed_prefix + suffix_len:
                    raise RuntimeError(f"Incorrect warmup input length on DP rank {rank}: {actual}")

print(input_len, prefix_len)
