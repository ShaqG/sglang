from pathlib import Path
from decimal import Decimal
import gzip, json, csv, statistics, shutil, re

ROOT = Path(r"C:\Users\admin\Documents\ChatGPT\DeepInfer\outputs\dgprof_216")
OUT = ROOT / "deliverables"
COMPARE = OUT / "traces" / "compare"
RAW = OUT / "traces" / "raw"
SHOTS = OUT / "screenshots"
for d in (COMPARE, RAW, SHOTS):
    d.mkdir(parents=True, exist_ok=True)

def load_gz_json(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)

def hw_events(trace):
    hw = next(
        x["pid"] for x in trace
        if x.get("ph") == "M" and x.get("name") == "process_name"
        and x.get("args", {}).get("name") == "Ascend Hardware"
    )
    evs = [x for x in trace if x.get("ph") == "X" and x.get("pid") == hw]
    evs.sort(key=lambda x: float(x["ts"]))
    return evs

def is_compute_kernel(x):
    n = str(x.get("name", ""))
    task_type = str(x.get("args", {}).get("Task Type", ""))
    if task_type in {"EVENT RECORD", "EVENT WAIT", "NOTIFY_WAIT_SQE", "NOTIFY_RECORD_SQE", "MODEL_WAIT_COMPLETE", "MODEL_EXECUTE"}:
        return False
    if n in {"MODEL_WAIT_COMPLETE", "MODEL_EXECUTE", "NOTIFY RECORD", "EVENT RECORD", "EVENT WAIT"}:
        return False
    return float(x.get("dur", 0)) > 0 and (task_type in {"AI_VECTOR_CORE", "MIX_AIV", "MIX_AIC", "AI_CORE", "COMMUNICATION", "SDMA_SQE", "AI_CPU"} or "aclnn" in n or "deep_gemm" in n.lower() or n in {"DynamicMxQuant", "RmsNorm", "AivKernel", "MoeDistributeDispatchV3", "MoeDistributeCombineV3", "InplacePartialRotaryMul", "SglSwigluGroupQuant", "mixed_quant_sparse_flash_mla", "cannbot_dsl_kernel_MqsmlaKernel___call___0_9ef7c7fc", "QuantSparseLightningIndexer", "KvCompressEpilogV2", "SglMhcPreSinkhornV2"})

Q = Decimal("0.001")

def metadata_events(pid, name, sort_index, lanes=((1, "timeline"),)):
    out = [
        {"name": "process_name", "pid": pid, "tid": 0, "ph": "M", "args": {"name": name}},
        {"name": "process_labels", "pid": pid, "tid": 0, "ph": "M", "args": {"labels": "DSV4.1 DEEPGEMM COMPARE"}},
        {"name": "process_sort_index", "pid": pid, "tid": 0, "ph": "M", "args": {"sort_index": sort_index}},
    ]
    for tid, lname in lanes:
        out.extend([
            {"name": "thread_name", "pid": pid, "tid": tid, "ph": "M", "args": {"name": lname}},
            {"name": "thread_sort_index", "pid": pid, "tid": tid, "ph": "M", "args": {"sort_index": tid}},
        ])
    return out

def _relative_interval(x, t0):
    start = (Decimal(str(x["ts"])) - Decimal(str(t0))).quantize(Q)
    # Absolute Ascend timestamps are ~1.8e15 us, beyond float64's 0.25 us
    # resolution. A window origin computed from floats can therefore sit a
    # fraction of a microsecond after the first event; clamp that tiny
    # negative offset so Perfetto does not drop the event as negative.
    if start < 0:
        start = Decimal("0.000")
    dur = Decimal(str(x.get("dur", 0))).quantize(Q)
    if dur <= 0:
        dur = Q
    return start, dur

def add_events(out, pid, events, source, t0, tid=None, suffix=""):
    """Emit kernel slices without overlapping X events on one Perfetto track.

    The raw trace timestamps are absolute microsecond values around 1.8e15.
    Converting them through float loses sub-microsecond precision and can make
    two non-overlapping kernels appear to overlap after rounding. Use Decimal
    for relative timestamps, then pack concurrent intervals into separate child
    lanes so Perfetto has no SLICE_SPILL_OVERLAPPING_COMPLETE_EVENT diagnostics.
    """
    converted = []
    for x in sorted(events, key=lambda item: Decimal(str(item["ts"]))):
        start, dur = _relative_interval(x, t0)
        converted.append((start, dur, x))

    if tid is not None:
        for start, dur, x in converted:
            out.append({
                "name": x["name"] + suffix,
                "pid": pid,
                "tid": tid,
                "ph": "X",
                "ts": float(start),
                "dur": float(dur),
                "args": {"source_trace": source},
            })
        return

    lane_ends = []
    assignments = []
    for start, dur, x in converted:
        end = start + dur
        lane = next((i for i, lane_end in enumerate(lane_ends) if start >= lane_end), None)
        if lane is None:
            lane = len(lane_ends)
            lane_ends.append(end)
        else:
            lane_ends[lane] = max(lane_ends[lane], end)
        assignments.append((lane, start, dur, x))

    for lane in range(max(len(lane_ends), 1)):
        out.append({
            "name": "thread_name",
            "pid": pid,
            "tid": lane + 1,
            "ph": "M",
            "args": {"name": "device kernels" if lane == 0 else f"device kernels (concurrent lane {lane + 1})"},
        })
        out.append({
            "name": "thread_sort_index",
            "pid": pid,
            "tid": lane + 1,
            "ph": "M",
            "args": {"sort_index": lane + 1},
        })
    for lane, start, dur, x in assignments:
        out.append({
            "name": x["name"] + suffix,
            "pid": pid,
            "tid": lane + 1,
            "ph": "X",
            "ts": float(start),
            "dur": float(dur),
            "args": {"source_trace": source},
        })

def add_summary(out, pid, name, span_us, args):
    out.append({
        "name": name,
        "pid": pid,
        "tid": 1,
        "ph": "X",
        "ts": 0.0,
        "dur": round(span_us, 3),
        "args": args,
    })

def call_groups(events, per_call):
    assert per_call > 0 and len(events) % per_call == 0, (len(events), per_call)
    calls = []
    for i in range(0, len(events), per_call):
        grp = events[i:i + per_call]
        ts0 = float(grp[0]["ts"])
        ts1 = max(float(x["ts"]) + float(x["dur"]) for x in grp)
        calls.append({"events": grp, "ts0": ts0, "ts1": ts1, "span": ts1 - ts0, "busy": sum(float(x["dur"]) for x in grp)})
    return calls

def choose_median_call(calls):
    med_busy = statistics.median(c["busy"] for c in calls)
    return min(calls, key=lambda c: (abs(c["busy"] - med_busy), abs(c["span"] - statistics.median(x["span"] for x in calls))))

def build_operator_graph():
    trace_path = ROOT / "fixed_ops_graph" / "trace_view.json"
    trace = json.load(open(trace_path, encoding="utf-8"))
    evs = hw_events(trace)
    labels = sorted(
        [x for x in trace if str(x.get("name", "")).endswith(("_cann", "_fixed")) and x.get("cat") == "cpu_op"],
        key=lambda x: float(x["ts"]),
    )
    by_label = {}
    for lab in labels:
        s = float(lab["ts"]); e = s + float(lab["dur"])
        by_label[lab["name"]] = [x for x in evs if s <= float(x["ts"]) <= e and is_compute_kernel(x)]
    cases = {
        "dsv41_lm_head_m32_compare_trace.json": {
            "title": "LM head BF16 -> FP32, M=32",
            "cann": "lm_head_m32_cann",
            "fixed": "lm_head_m32_fixed",
            "cann_per": 2,
            "fixed_per": 1,
        },
        "dsv41_shared_wq_b_m512_compare_trace.json": {
            "title": "Shared attention + indexer WQ-B, M=512",
            "cann": "shared_wq_b_m512_cann",
            "fixed": "shared_wq_b_m512_fixed",
            "cann_per": 4,
            "fixed_per": 4,
        },
        "dsv41_engram_wkv_m1_compare_trace.json": {
            "title": "Engram WKV, M=1",
            "cann": "engram_wkv_m1_cann",
            "fixed": "engram_wkv_m1_fixed",
            "cann_per": 2,
            "fixed_per": 2,
        },
        "dsv41_engram_wkv_m8_compare_trace.json": {
            "title": "Engram WKV, M=8",
            "cann": "engram_wkv_m8_cann",
            "fixed": "engram_wkv_m8_fixed",
            "cann_per": 2,
            "fixed_per": 3,
        },
    }
    results = {}
    for fname, cfg in cases.items():
        cann_calls = call_groups(by_label[cfg["cann"]], cfg["cann_per"])
        fixed_calls = call_groups(by_label[cfg["fixed"]], cfg["fixed_per"])
        cann = choose_median_call(cann_calls)
        fixed = choose_median_call(fixed_calls)
        pids = {"cann": 51001, "fixed": 51002, "cann_span": 51003, "fixed_span": 51004}
        out = []
        out += metadata_events(pids["cann"], f"[CANN] {cfg['title']} | {len(cann['events'])} kernels, {cann['busy']:.2f} us", 10, lanes=())
        out += metadata_events(pids["fixed"], f"[DeepGEMM] {cfg['title']} | {len(fixed['events'])} kernel{'s' if len(fixed['events']) != 1 else ''}, {fixed['busy']:.2f} us", 20, lanes=())
        out += metadata_events(pids["cann_span"], f"[CANN] span {cann['span']:.2f} us", 30)
        out += metadata_events(pids["fixed_span"], f"[DeepGEMM] span {fixed['span']:.2f} us", 40)
        add_events(out, pids["cann"], cann["events"], "CANN", cann["ts0"])
        add_events(out, pids["fixed"], fixed["events"], "DeepGEMM", fixed["ts0"])
        add_summary(out, pids["cann_span"], f"CANN: {len(cann['events'])} kernels, device {cann['busy']:.2f} us, span {cann['span']:.2f} us", cann["span"], {"kernels": len(cann["events"]), "device_us": round(cann["busy"], 3), "span_us": round(cann["span"], 3)})
        add_summary(out, pids["fixed_span"], f"DeepGEMM: {len(fixed['events'])} kernels, device {fixed['busy']:.2f} us, span {fixed['span']:.2f} us", fixed["span"], {"kernels": len(fixed["events"]), "device_us": round(fixed["busy"], 3), "span_us": round(fixed["span"], 3)})
        json.dump(out, open(COMPARE / fname, "w", encoding="utf-8"), separators=(",", ":"))
        results[cfg["title"]] = {
            "file": fname,
            "cann": {"kernels": len(cann["events"]), "device_us": round(cann["busy"], 3), "span_us": round(cann["span"], 3), "calls": len(cann_calls)},
            "deepgemm": {"kernels": len(fixed["events"]), "device_us": round(fixed["busy"], 3), "span_us": round(fixed["span"], 3), "calls": len(fixed_calls)},
            "delta_pct": round((fixed["busy"] / cann["busy"] - 1.0) * 100.0, 2),
        }
    # Copy raw operator graph trace for direct import.
    shutil.copy2(trace_path, RAW / "dsv41_operator_graph_raw_trace.json")
    return results

def full_model_lm_events(evs, kind):
    out = []
    for x in evs:
        n = str(x["name"]); d = float(x.get("dur", 0))
        if d < 350:
            continue
        if kind == "off" and n.startswith("aclnnMatmul_MatMulV3Common"):
            out.append(x)
        elif kind in ("on", "fixed") and "129280" in n and "gemm" in n.lower():
            out.append(x)
    return out

def stats_window(evs, a, b):
    seg = [x for x in evs if float(x["ts"]) < b and float(x["ts"]) + float(x.get("dur", 0)) > a]
    keep = [x for x in seg if is_compute_kernel(x)]
    intervals = sorted((max(a, float(x["ts"])), min(b, float(x["ts"]) + float(x.get("dur", 0)))) for x in keep)
    union = 0.0; s = e = None
    for x, y in intervals:
        if y <= x:
            continue
        if s is None:
            s, e = x, y
        elif x <= e:
            e = max(e, y)
        else:
            union += e - s; s, e = x, y
    if s is not None:
        union += e - s
    dg = [x for x in keep if "deep_gemm" in str(x["name"]).lower()]
    return {
        "span_ms": round((b - a) / 1000.0, 3),
        "busy_ms": round(union / 1000.0, 3),
        "kernel_sum_ms": round(sum(float(x["dur"]) for x in keep) / 1000.0, 3),
        "kernels": len(keep),
        "deepgemm_calls": len(dg),
        "deepgemm_ms": round(sum(float(x["dur"]) for x in dg) / 1000.0, 3),
        "events": keep,
        "a": a, "b": b,
    }

def build_full_model():
    configs = [
        ("off2_run", "off", "CANN OFF"),
        ("on2_run", "on", "b970 ON"),
        ("fixed_run", "fixed", "cbed02f111 default"),
    ]
    prefill = {}
    decode = {}
    for tag, kind, label in configs:
        trace = load_gz_json(ROOT / "results" / f"{tag}_trace_view.json.gz")
        evs = hw_events(trace)
        lms = full_model_lm_events(evs, kind)
        chunks = []
        for ci in range(1, 8):
            a = float(lms[ci - 1]["ts"]) + float(lms[ci - 1]["dur"])
            b = float(lms[ci]["ts"]) + float(lms[ci]["dur"])
            chunks.append(stats_window(evs, a, b))
        med_span = statistics.median(c["span_ms"] for c in chunks)
        best = min(chunks, key=lambda c: abs(c["span_ms"] - med_span))
        prefill[label] = {"chunks": chunks, "best": best, "median": {
            k: round(statistics.median(c[k] for c in chunks), 3)
            for k in ("span_ms", "busy_ms", "kernel_sum_ms", "kernels", "deepgemm_calls", "deepgemm_ms")
        }}
        cycles = []
        for i in range(8, len(lms) - 2):
            d1 = (float(lms[i + 1]["ts"]) - float(lms[i]["ts"])) / 1000.0
            d2 = (float(lms[i + 2]["ts"]) - float(lms[i + 1]["ts"])) / 1000.0
            if 12.0 < d1 < 25.0 and 2.0 < d2 < 6.0:
                a = float(lms[i]["ts"]); b = float(lms[i + 2]["ts"])
                st = stats_window(evs, a, b)
                st["lm_index"] = i
                cycles.append(st)
        med_cycle = statistics.median(c["span_ms"] for c in cycles)
        best_cycle = min(cycles, key=lambda c: abs(c["span_ms"] - med_cycle))
        decode[label] = {"cycles": cycles, "best": best_cycle, "median": {
            k: round(statistics.median(c[k] for c in cycles), 3)
            for k in ("span_ms", "busy_ms", "kernel_sum_ms", "kernels", "deepgemm_calls", "deepgemm_ms")
        }}
    # Prefill comparison trace
    pids = {"off": 52001, "on": 52002, "fixed": 52003, "off_span": 52004, "on_span": 52005, "fixed_span": 52006, "on_dg": 52007, "fixed_dg": 52008}
    out = []
    for idx, (key, label) in enumerate([("off", "CANN OFF"), ("on", "b970 ON"), ("fixed", "cbed02f111 default")]):
        b = prefill[label]["best"]
        dg_n = b["deepgemm_calls"]
        out += metadata_events(pids[key], f"[{label}] prefill chunk {b['kernels']}k/{b['span_ms']:.2f}ms | DeepGEMM {dg_n}", 10 + idx * 10, lanes=())
        add_events(out, pids[key], b["events"], tag if False else label, b["a"])
        # DeepGEMM-only track
        if key in ("on", "fixed"):
            dg = [x for x in b["events"] if "deep_gemm" in str(x["name"]).lower()]
            out += metadata_events(pids[key + "_dg"], f"[{label}] DeepGEMM calls {len(dg)}", 10 + idx * 10 + 5, lanes=())
            add_events(out, pids[key + "_dg"], dg, label, b["a"])
    # Span bars
    for pid, label in [(pids["off_span"], "CANN OFF"), (pids["on_span"], "b970 ON"), (pids["fixed_span"], "cbed02f111 default")]:
        b = prefill[label]["best"]
        out += metadata_events(pid, f"[{label}] span {b['span_ms']:.2f} ms | DeepGEMM {b['deepgemm_calls']}", 80 + pid % 10)
        add_summary(out, pid, f"{label}: prefill chunk span {b['span_ms']:.2f} ms | device busy {b['busy_ms']:.2f} ms | DeepGEMM {b['deepgemm_calls']}", b["span_ms"] * 1000.0, {"deepgemm_calls": b["deepgemm_calls"], "span_ms": b["span_ms"]})
    json.dump(out, open(COMPARE / "dsv41_full_model_prefill_chunk_compare_trace.json", "w", encoding="utf-8"), separators=(",", ":"))

    # Decode cycle comparison trace
    pids = {"off": 53001, "on": 53002, "fixed": 53003, "off_span": 53004, "on_span": 53005, "fixed_span": 53006, "on_dg": 53007, "fixed_dg": 53008}
    out = []
    for idx, (key, label) in enumerate([("off", "CANN OFF"), ("on", "b970 ON"), ("fixed", "cbed02f111 default")]):
        b = decode[label]["best"]
        dg_n = b["deepgemm_calls"]
        out += metadata_events(pids[key], f"[{label}] decode verify cycle {b['kernels']}k/{b['span_ms']:.2f}ms | DeepGEMM {dg_n}", 10 + idx * 10, lanes=())
        add_events(out, pids[key], b["events"], label, b["a"])
        if key in ("on", "fixed"):
            dg = [x for x in b["events"] if "deep_gemm" in str(x["name"]).lower()]
            out += metadata_events(pids[key + "_dg"], f"[{label}] DeepGEMM calls {len(dg)}", 10 + idx * 10 + 5, lanes=())
            add_events(out, pids[key + "_dg"], dg, label, b["a"])
    for pid, label in [(pids["off_span"], "CANN OFF"), (pids["on_span"], "b970 ON"), (pids["fixed_span"], "cbed02f111 default")]:
        b = decode[label]["best"]
        out += metadata_events(pid, f"[{label}] decode cycle {b['span_ms']:.2f} ms | DeepGEMM {b['deepgemm_calls']}", 80 + pid % 10)
        add_summary(out, pid, f"{label}: decode verify cycle {b['span_ms']:.2f} ms | DeepGEMM {b['deepgemm_calls']}", b["span_ms"] * 1000.0, {"deepgemm_calls": b["deepgemm_calls"], "span_ms": b["span_ms"]})
    json.dump(out, open(COMPARE / "dsv41_full_model_decode_cycle_compare_trace.json", "w", encoding="utf-8"), separators=(",", ":"))

    def pack(summary):
        return {"median": summary["median"], "representative": {k: summary["best"][k] for k in ("span_ms", "busy_ms", "kernel_sum_ms", "kernels", "deepgemm_calls", "deepgemm_ms", "a", "b")}}
    return {
        "prefill": {k: pack(v) for k, v in prefill.items()},
        "decode": {k: pack(v) for k, v in decode.items()},
    }

def end_to_end():
    P = ROOT / "results"
    tags = [("off2_run", "CANN OFF"), ("on2_run", "b970 ON"), ("fixed_run", "cbed02f111 default")]
    data = {t: {r["i"]: r for r in map(json.loads, open(P / f"{t}.jsonl", encoding="utf-8"))} for t, _ in tags}
    out = {}
    for label, b in [("decode_1024_to_128_b4", 30), ("prefill_4096_to_1_b4", 10), ("prefill_4096_to_1_b8", 40), ("verify_4096_to_16_b4", 20)]:
        out[label] = {}
        for t, name in tags:
            r = [data[t][b + i] for i in range(7)]
            out[label][name] = {
                "median_ms": round(statistics.median(x["s"] for x in r) * 1000.0, 2),
                "mean_ms": round(statistics.mean(x["s"] for x in r) * 1000.0, 2),
                "mean_tps": round(sum(x["n"] * x["out"] for x in r) / sum(x["s"] for x in r), 2),
                "mean_accept_len": round(statistics.mean(m.get("spec_accept_length") or 0 for x in r for m in x["meta"]), 3),
                "total_verify_ct": sum((m.get("spec_verify_ct") or 0) for x in r for m in x["meta"]),
            }
    return out

op_graph = build_operator_graph()
full = build_full_model()
e2e = end_to_end()
op_metrics = json.load(open(ROOT / "fixed_ops_graph" / "metrics.json", encoding="utf-8"))
metrics = {"operator_graph_replay_us": op_metrics, "operator_profiler": op_graph, "full_model": full, "end_to_end": e2e}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
with open(OUT / "metrics.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["section", "case", "metric", "off", "b970_on", "fixed"])
    for case, vals in e2e.items():
        for key in ("median_ms", "mean_tps", "mean_accept_len"):
            w.writerow(["end_to_end", case, key, vals["CANN OFF"][key], vals["b970 ON"][key], vals["cbed02f111 default"][key]])
    for case, vals in op_graph.items():
        w.writerow(["operator_profiler", case, "device_us", vals["cann"]["device_us"], "", vals["deepgemm"]["device_us"]])
    flabels = ["CANN OFF", "b970 ON", "cbed02f111 default"]
    for section in ("prefill", "decode"):
        for metric_name in ("span_ms", "deepgemm_calls", "deepgemm_ms", "busy_ms"):
            w.writerow([f"full_model_{section}", "median", metric_name] + [full[section][lbl]["median"][metric_name] for lbl in flabels])
print(json.dumps(metrics, indent=2))




