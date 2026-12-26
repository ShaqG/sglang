#!/usr/bin/env python3
"""SGLang streaming benchmark for high prefix-cache-hit 1M/1K workload."""
import argparse
import asyncio
import hashlib
import json
import random
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
from tokenizers import Tokenizer

P = argparse.ArgumentParser()
P.add_argument('tag')
P.add_argument('--length', type=int, default=1_000_000)
P.add_argument('--out', type=int, default=1024)
P.add_argument('--common-len', type=int, default=990_208)
P.add_argument('--seed', type=int, default=251225)
P.add_argument('--count', type=int, default=44)
P.add_argument('--concurrency', type=int, default=22)
P.add_argument('--gap', type=float, default=0.0)
P.add_argument('--url', default='http://127.0.0.1:30000/generate')
P.add_argument('--dir', default='sgl_cache99_results')
P.add_argument('--model-dir', default='/mnt/weight/HF-DeepSeek-V4-Flash/DeepSeek-V4-Flash-BF16-W8A8-MXFP8')
P.add_argument('--warmup', action='store_true')
P.add_argument('--check', action='store_true')
P.add_argument('--dry', action='store_true')
A = P.parse_args()

ROOT = Path(A.dir)
ROOT.mkdir(exist_ok=True)
MODEL = Path(A.model_dir)
TOK = Tokenizer.from_file(str(MODEL / 'tokenizer.json'))
assert A.length == 1_000_000, 'this evidence run is fixed to 1,000,000 input tokens'
assert 0 < A.common_len < A.length
assert A.common_len % 1024 == 0, 'common prefix must be aligned to 1024 tokens for PCP8/page128'


def enc(text):
    return TOK.encode(text, add_special_tokens=False).ids


def emit(obj):
    print(json.dumps(obj, ensure_ascii=False), flush=True)


BOS = enc('<｜begin▁of▁sentence｜>')
USER = enc('<｜User｜>')
ASSISTANT = enc('<｜Assistant｜></think>')
assert BOS and USER and ASSISTANT, 'special tokenizer check failed'

# One fixed corpus shared by every measured request. Every row is deterministic.
HEADER_TEXT = (
    '<｜begin▁of▁sentence｜><｜User｜>'
    'Read the shared operations archive and retain its facts. '
    'This corpus is common to every request in this cache-hit benchmark.\n'
)
HEADER = enc(HEADER_TEXT)
assert len(HEADER) < A.common_len

FIXED_ROWS = []
for j in range(128):
    zone = ('north', 'south', 'west', 'east', 'central', 'upper', 'lower', 'outer')[j % 8]
    noun = ('river', 'creek', 'delta', 'wetland', 'marsh', 'pond', 'stream', 'canal', 'lake', 'spring')[j % 10]
    condition = (
        'flowing gently', 'undisturbed', 'clear after the storm', 'slightly cloudy',
        'partially shaded', 'running slowly', 'shallow in places', 'cold and still',
        'dotted with water lilies', 'bordered by willows'
    )[(j * 7) % 10]
    text = (
        f'Shared archive row {j + 1}: station {j + 1} is in the {zone} {noun}. '
        f'The water is {condition}. The field team recorded {6 + (j * 11) % 24} degrees '
        f'and a depth of {16 + (j * 17) % 179} cm. A sample was collected for analysis.\n'
    )
    FIXED_ROWS.append(enc(text))

common_tail = []
row_idx = 0
while len(HEADER) + len(common_tail) < A.common_len:
    row = FIXED_ROWS[row_idx % len(FIXED_ROWS)]
    need = A.common_len - len(HEADER) - len(common_tail)
    common_tail.extend(row[:need])
    row_idx += 1
COMMON = HEADER + common_tail
assert len(COMMON) == A.common_len

TAIL_LEN = A.length - A.common_len
assert TAIL_LEN > 0

NATURAL_TAIL_ROWS = []
for j in range(48):
    text = (
        f'Unique archive note block {j + 1}: the survey team used sealed sample bottles, '
        f'checked instrument calibration, recorded weather observations, and signed the chain-of-custody form.\n'
    )
    NATURAL_TAIL_ROWS.append(enc(text))


def make_request(i, out_tokens, check_mode=False):
    r = random.Random(A.seed + i)
    code = str(r.randint(10_000_000, 99_999_999))
    project = f'Juniper-{r.randint(1000, 9999)}-{r.randint(100, 999)}'
    unique_header = enc(
        f'\nUNIQUE REQUEST {i}. This request has its own archive tail. '
        f'Project {project} is unique to request {i}.\n'
    )
    needle = enc(
        f'\nIMPORTANT: The unique verification code for project {project} is {code}. '
        f'Remember this exact eight-digit code.\n'
    )
    ask = (
        f'\nQuestion: What is the unique verification code for project {project}? '
        'Reply with just the eight digits. Do not include any other text.'
    )
    suffix = enc(ask) + ASSISTANT
    room = TAIL_LEN - len(unique_header) - len(needle) - len(suffix)
    assert room >= 0, (TAIL_LEN, len(unique_header), len(needle), len(suffix))
    filler = []
    # The filler must not accidentally embed the shared corpus verbatim at a page boundary.
    local_rows = list(NATURAL_TAIL_ROWS)
    r.shuffle(local_rows)
    local_idx = 0
    while len(filler) < room:
        row = local_rows[local_idx % len(local_rows)]
        need = room - len(filler)
        filler.extend(row[:need])
        local_idx += 1
    tail = unique_header + needle + filler + suffix
    assert len(tail) == TAIL_LEN, (len(tail), TAIL_LEN)
    ids = COMMON + tail
    assert len(ids) == A.length, (len(ids), A.length)
    assert ids[:A.common_len] == COMMON
    payload = {
        'input_ids': ids,
        'sampling_params': {
            'temperature': 0,
            'max_new_tokens': out_tokens,
            'ignore_eos': True,
        },
        'stream': True,
    }
    wire = json.dumps(payload, separators=(',', ':')).encode('utf-8')
    meta = {
        'index': i,
        'seed': A.seed + i,
        'needle': code,
        'project': project,
        'common_len': A.common_len,
        'tail_len': TAIL_LEN,
        'body_sha256': hashlib.sha256(wire).hexdigest(),
    }
    return wire, meta


async def request_one(client, wire, row, expected_out, check_mode):
    row['utc'] = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    row['start_s'] = start
    stamps = []
    final_text = ''
    last_meta = {}
    cached_tokens = 0
    reason = None
    complete = False
    try:
        async with client.post(
            A.url, data=wire, headers={'Content-Type': 'application/json'}
        ) as resp:
            if resp.status != 200:
                body = (await resp.text())[:1000]
                raise RuntimeError(f'HTTP {resp.status}: {body}')
            async for line in resp.content:
                if not line.startswith(b'data:'):
                    continue
                raw = line[5:].strip()
                if raw == b'[DONE]':
                    complete = True
                    break
                obj = json.loads(raw)
                meta = obj.get('meta_info') or {}
                if meta:
                    last_meta = dict(meta)
                    if meta.get('cached_tokens') is not None:
                        cached_tokens = max(cached_tokens, int(meta.get('cached_tokens') or 0))
                final_text = obj.get('text', final_text)
                n = int(meta.get('completion_tokens') or 0)
                now = time.perf_counter()
                if n and (not stamps or n > stamps[-1][0]):
                    stamps.append([n, now - start])
                    if len(stamps) == 1:
                        emit({'index': row['index'], 'ttft_s': stamps[0][1], 'prompt': meta.get('prompt_tokens')})
                if meta.get('finish_reason') is not None:
                    reason = meta['finish_reason']
    except Exception as exc:
        row['error'] = repr(exc)
    end = time.perf_counter()

    inp = int(last_meta.get('prompt_tokens') or 0)
    out = int(last_meta.get('completion_tokens') or 0)
    ttft = stamps[0][1] if stamps else None
    tpot = ((stamps[-1][1] - ttft) * 1000.0 / (out - 1)) if len(stamps) > 1 and out > 1 else None
    if check_mode:
        correct = final_text.strip() == row['needle']
    else:
        correct = bool(re.match(r'^\s*' + re.escape(row['needle']) + r'(?!\d)', final_text))
    finish_type = reason.get('type') if isinstance(reason, dict) else reason
    valid = bool(
        complete
        and finish_type in ('length', 'stop')
        and inp == A.length
        and out == expected_out
        and stamps
        and stamps[0][0] == 1
        and stamps[-1][0] == out
        and cached_tokens >= 0
    )
    row.update(
        end_s=end,
        duration_s=end - start,
        input_tokens=inp,
        output_tokens=out,
        cached_tokens=cached_tokens,
        cached_ratio=(cached_tokens / inp) if inp else 0.0,
        uncached_tokens=inp - cached_tokens,
        finish=reason,
        valid=valid,
        correct=correct,
        ttft_s=ttft,
        tpot_ms=tpot,
        preview=final_text[:300],
        meta_info=last_meta,
    )
    emit(row)
    (ROOT / f'{A.tag}.{row["index"]}.json').write_text(
        json.dumps(dict(**row, text=final_text, timing=stamps), ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    return row


def overlap_stats(rows):
    events = []
    for r in rows:
        events.append((r['start_s'], 1))
        events.append((r['end_s'], -1))
    events.sort(key=lambda x: (x[0], x[1]))
    active = 0
    peak = 0
    area = 0.0
    last_t = None
    for ts, delta in events:
        if last_t is not None and ts > last_t:
            area += active * (ts - last_t)
        active += delta
        peak = max(peak, active)
        last_t = ts
    span = max(r['end_s'] for r in rows) - min(r['start_s'] for r in rows)
    return {
        'peak_active_requests': peak,
        'time_weighted_mean_active_requests': area / span if span > 0 else 0.0,
    }


async def main():
    prepared = [make_request(i, A.out) for i in range(A.count)]
    warmup_wire = None
    warmup_meta = None
    if A.warmup:
        warmup_wire, warmup_meta = make_request(-1000, 1, check_mode=A.check)

    emit({
        'args': vars(A),
        'common_prefix_tokens': len(COMMON),
        'tail_tokens': TAIL_LEN,
        'prepared_bytes': len(prepared[0][0]),
        'first_meta': prepared[0][1],
    })
    if A.dry:
        return

    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as client:
        if A.warmup:
            wrow = await request_one(client, warmup_wire, warmup_meta, 1, A.check)
            (ROOT / f'{A.tag}.warmup.json').write_text(
                json.dumps(wrow, ensure_ascii=False, indent=2), encoding='utf-8'
            )

        gate = asyncio.Semaphore(A.concurrency)

        async def one(i):
            await asyncio.sleep(i * A.gap)
            async with gate:
                wire, row = prepared[i]
                return await request_one(client, wire, row, A.out, A.check)

        rows = await asyncio.gather(*(one(i) for i in range(A.count)))

    elapsed = max(r['end_s'] for r in rows) - min(r['start_s'] for r in rows)
    good = [r for r in rows if r['valid'] and r['correct']]
    input_tokens = sum(r['input_tokens'] for r in rows)
    cached_tokens = sum(r['cached_tokens'] for r in rows)
    uncached_tokens = sum(r['uncached_tokens'] for r in rows)
    output_tokens = sum(r['output_tokens'] for r in rows)
    ratios = [r['cached_ratio'] for r in rows]
    ttfts = [r['ttft_s'] for r in rows if r['ttft_s'] is not None]
    tpots = [r['tpot_ms'] for r in rows if r['tpot_ms'] is not None]
    overlap = overlap_stats(rows)
    summary = {
        'args': vars(A),
        'count': len(rows),
        'concurrency': A.concurrency,
        'continuous_refill': A.count > A.concurrency,
        'elapsed_s': elapsed,
        'input_tokens_total': input_tokens,
        'cached_tokens_total': cached_tokens,
        'uncached_tokens_total': uncached_tokens,
        'output_tokens_total': output_tokens,
        'actual_cache_hit_ratio': cached_tokens / input_tokens if input_tokens else 0.0,
        'input_tok_s': input_tokens / elapsed,
        'logical_input_tok_s': input_tokens / elapsed,
        'uncached_input_tok_s': uncached_tokens / elapsed,
        'input_qps': len(rows) / elapsed,
        'output_tok_s': output_tokens / elapsed,
        'valid_correct': len(good),
        'all_valid_correct': len(good) == len(rows),
        'cache_ratio_min': min(ratios),
        'cache_ratio_median': statistics.median(ratios),
        'cache_ratio_max': max(ratios),
        'ttft_median_s': statistics.median(ttfts) if ttfts else None,
        'ttft_min_s': min(ttfts) if ttfts else None,
        'ttft_max_s': max(ttfts) if ttfts else None,
        'tpot_median_ms': statistics.median(tpots) if tpots else None,
        'tpot_min_ms': min(tpots) if tpots else None,
        'tpot_max_ms': max(tpots) if tpots else None,
        **overlap,
    }
    emit(summary)
    (ROOT / f'{A.tag}.json').write_text(
        json.dumps(dict(**summary, requests=rows, warmup=warmup_meta), ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    if len(good) != len(rows):
        sys.exit(2)


if __name__ == '__main__':
    asyncio.run(main())
