import json, shutil, statistics
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT
RAW = OUT / "traces" / "raw"
RAW_GRAPH = OUT / "traces" / "raw_graph"
COMPARE = OUT / "traces" / "compare"
BEFORE = OUT / "traces" / "before"
AFTER = OUT / "traces" / "after"
for d in (RAW, RAW_GRAPH, COMPARE, BEFORE, AFTER):
    d.mkdir(parents=True, exist_ok=True)
EAGER_SRC = RAW
GRAPH_SRC = RAW_GRAPH

def load(p): return json.load(open(p, encoding="utf-8"))
def dec(v): return Decimal(str(v))
def round6(v): return float(Decimal(v).quantize(Decimal("0.000001")))

def kernel_events(d, graph=False):
    pid, tid = (1472, 27) if graph else (1472, 61)
    evs=[]
    for x in d:
        if x.get("ph")!="X" or x.get("pid")!=pid or x.get("tid")!=tid: continue
        n=str(x.get("name",""))
        if "kernel" in n or n.startswith("aclnn"): evs.append(x)
    evs.sort(key=lambda x: dec(x["ts"]))
    return evs

def free_events(d):
    return [x for x in d if x.get("ph")=="X" and x.get("pid")==2016 and x.get("tid")==3]

def clip_free(evs, t0, t1):
    t0d,t1d=dec(t0),dec(t1)
    out=[]
    for x in evs:
        s=dec(x["ts"]); e=s+dec(x.get("dur",0))
        cs=max(s,t0d); ce=min(e,t1d)
        if ce-cs > Decimal("0.000001"):
            out.append({"name":"Free","ts":round6(cs-t0d),"dur":round6(ce-cs)})
    return out

def rel(evs,t0):
    t0d=dec(t0)
    return [{"name":x.get("name",""),"ts":round6(dec(x["ts"])-t0d),"dur":round6(dec(x.get("dur",0)))} for x in evs]

def call_windows(dev, per_call):
    calls=[]
    for i in range(0,len(dev),per_call):
        grp=dev[i:i+per_call]
        if len(grp)!=per_call: continue
        t0=dec(grp[0]["ts"]); t1=dec(grp[-1]["ts"])+dec(grp[-1]["dur"])
        busy=sum((dec(x["dur"]) for x in grp),Decimal(0))
        calls.append({"index":i//per_call,"grp":grp,"t0":t0,"t1":t1,"span":t1-t0,"busy":busy})
    return calls

def stats(dev, free_raw, t0, t1):
    busy=sum((dec(x["dur"]) for x in dev),Decimal(0))
    span=dec(t1)-dec(t0)
    fr=clip_free(free_raw,t0,t1)
    free_sum=sum((dec(x["dur"]) for x in fr),Decimal(0))
    return {"kernels":len(dev),"device_us":round(float(busy),3),"span_us":round(float(span),3),"internal_free_us":round(float(free_sum),3),"free_events":fr,"events":rel(dev,t0),"t0":t0,"t1":t1}

def select_eager(td, pd, tile_per, torch_per):
    tk=kernel_events(td,False); pk=kernel_events(pd,False)
    assert len(tk)%tile_per==0 and len(pk)%torch_per==0
    tcs=call_windows(tk,tile_per); pcs=call_windows(pk,torch_per)
    t_med=statistics.median([float(c["busy"]) for c in tcs])
    p_med=statistics.median([float(c["busy"]) for c in pcs])
    tc=min(tcs,key=lambda c:abs(float(c["busy"])-t_med))
    pc=min(pcs,key=lambda c:abs(float(c["busy"])-p_med))
    ts=stats(tc["grp"],free_events(td),tc["t0"],tc["t1"])
    ps=stats(pc["grp"],free_events(pd),pc["t0"],pc["t1"])
    return ps,ts

def select_graph(td, pd, op, calls=20):
    tk=kernel_events(td,True); pk=kernel_events(pd,True)
    torch_per=3 if op=="fused_weight" else 30
    assert len(tk)==calls and len(pk)==calls*torch_per
    ts=stats(tk,free_events(td),tk[0]["ts"],dec(tk[-1]["ts"])+dec(tk[-1]["dur"]))
    ps=stats(pk,free_events(pd),pk[0]["ts"],dec(pk[-1]["ts"])+dec(pk[-1]["dur"]))
    return ps,ts

def meta(pid, name, sort_index, thread_name):
    return [
        {"name":"process_name","pid":pid,"tid":0,"ph":"M","args":{"name":name}},
        {"name":"process_labels","pid":pid,"tid":0,"ph":"M","args":{"labels":"PERFETTO COMPARE"}},
        {"name":"process_sort_index","pid":pid,"tid":0,"ph":"M","args":{"sort_index":sort_index}},
        {"name":"thread_name","pid":pid,"tid":1,"ph":"M","args":{"name":thread_name}},
        {"name":"thread_sort_index","pid":pid,"tid":1,"ph":"M","args":{"sort_index":1}},
    ]

def add_events(out,pid,evs,source):
    for x in evs:
        out.append({"name":x["name"],"pid":pid,"tid":1,"ph":"X","ts":x["ts"],"dur":x["dur"],"args":{"source_trace":source}})

def summary_text(side, s, mode):
    kword="kernel" if s["kernels"]==1 else "kernels"
    return f"{side}: {s['kernels']} {kword} | device {s['device_us']:.2f} us | span {s['span_us']:.2f} us | internal Free {s['internal_free_us']:.2f} us"

def add_summary(out,pid,side,s,source):
    out.append({"name":summary_text(side,s,"eager"),"pid":pid,"tid":1,"ph":"X","ts":0.0,"dur":s["span_us"],"args":{"side":side,"derived_from":source,"kernel_count":s["kernels"],"device_us":s["device_us"],"span_us":s["span_us"],"internal_free_us":s["internal_free_us"]}})

def add_empty_free_note(out, pid, side, s, source):
    """Make a zero internal-Free result visible in Perfetto without inventing a gap."""
    if s["free_events"]:
        return
    out.append({"name": f"{side}: 0.000 us internal Free (no idle gap)", "pid": pid, "tid": 1,
                "ph": "X", "ts": 0.0, "dur": 0.01,
                "args": {"side": side, "derived_from": source, "internal_free_us": 0.0,
                         "note": "no inter-kernel idle gap inside the kernel window"}})

def write_single(path, side, s, source, mode):
    pids={"summary":53001,"kernel":53002,"free":53003}
    out=[]
    out+=meta(pids["summary"],f"{side} {s['kernels']}k / {s['device_us']:.2f}us",10,"call window" if mode=="eager" else "replay window")
    out+=meta(pids["kernel"],f"{side} device kernels",20,"device kernels")
    out+=meta(pids["free"],f"{side} Free {s['internal_free_us']:.2f}us",30,"Free (idle)")
    add_summary(out,pids["summary"],side,s,source)
    add_events(out,pids["kernel"],s["events"],source)
    add_events(out,pids["free"],s["free_events"],source)
    add_empty_free_note(out,pids["free"],side,s,source)
    json.dump(out,open(path,"w",encoding="utf-8"),separators=(",",":"))

def write_compare(path, ps, ts, before_src, after_src, mode):
    pids={"bs":54001,"as":54002,"bk":54003,"ak":54004,"bf":54005,"af":54006}
    out=[]
    out+=meta(pids["bs"],f"BEFORE {ps['kernels']}k / {ps['device_us']:.2f}us",10,"before call span" if mode=="eager" else "before replay span")
    out+=meta(pids["as"],f"AFTER {ts['kernels']}k / {ts['device_us']:.2f}us",20,"after call span" if mode=="eager" else "after replay span")
    out+=meta(pids["bk"],f"BEFORE device kernels",30,"device kernels")
    out+=meta(pids["ak"],f"AFTER device kernels",40,"device kernels")
    out+=meta(pids["bf"],f"BEFORE Free {ps['internal_free_us']:.2f}us",50,"Free (idle)")
    out+=meta(pids["af"],f"AFTER Free {ts['internal_free_us']:.2f}us",60,"Free (idle)")
    add_summary(out,pids["bs"],"BEFORE",ps,before_src)
    add_summary(out,pids["as"],"AFTER",ts,after_src)
    add_events(out,pids["bk"],ps["events"],before_src)
    add_events(out,pids["ak"],ts["events"],after_src)
    add_events(out,pids["bf"],ps["free_events"],before_src)
    add_events(out,pids["af"],ts["free_events"],after_src)
    add_empty_free_note(out,pids["bf"],"BEFORE",ps,before_src)
    add_empty_free_note(out,pids["af"],"AFTER",ts,after_src)
    json.dump(out,open(path,"w",encoding="utf-8"),separators=(",",":"))

def build_case(op, mode):
    if mode=="eager":
        td=load(EAGER_SRC/f"{op}_tilelang_trace.json")
        pd=load(EAGER_SRC/f"{op}_torch_native_trace.json")
        tile_per,torch_per=(1,30) if op=="engram_gate_fwd" else (1,3)
        ps,ts=select_eager(td,pd,tile_per,torch_per)
        before_src=f"{op}_torch_native_trace.json"; after_src=f"{op}_tilelang_trace.json"
    else:
        td=load(GRAPH_SRC/f"{op}_tilelang_graph_trace.json")
        pd=load(GRAPH_SRC/f"{op}_torch_native_graph_trace.json")
        ps,ts=select_graph(td,pd,op,20)
        before_src=f"{op}_torch_native_graph_trace.json"; after_src=f"{op}_tilelang_graph_trace.json"
    short={"engram_gate_fwd":"engram_gate","fused_weight":"fused_weight"}[op]
    write_single(BEFORE/f"{short}_{mode}_before_trace.json","BEFORE",ps,before_src,mode)
    write_single(AFTER/f"{short}_{mode}_after_trace.json","AFTER",ts,after_src,mode)
    write_compare(COMPARE/f"{short}_{mode}_compare_trace.json",ps,ts,before_src,after_src,mode)
    return {"op":op,"mode":mode,"before":{k:ps[k] for k in ("kernels","device_us","span_us","internal_free_us")},"after":{k:ts[k] for k in ("kernels","device_us","span_us","internal_free_us")},"speedup_device":round(ps["device_us"]/ts["device_us"],3),"speedup_span":round(ps["span_us"]/ts["span_us"],3),"before_file":f"traces/before/{short}_{mode}_before_trace.json","after_file":f"traces/after/{short}_{mode}_after_trace.json","compare_file":f"traces/compare/{short}_{mode}_compare_trace.json"}

metrics=[]
for op in ("engram_gate_fwd","fused_weight"):
    for mode in ("eager","graph"):
        metrics.append(build_case(op,mode))

json.dump(metrics,open(OUT/"metrics.json","w",encoding="utf-8"),indent=2)
with open(OUT/"metrics.csv","w",encoding="utf-8") as f:
    f.write("mode,op,before_kernels,after_kernels,before_device_us,after_device_us,before_span_us,after_span_us,before_internal_free_us,after_internal_free_us,speedup_device,speedup_span,before_file,after_file,compare_file\n")
    for m in metrics:
        b,a=m["before"],m["after"]
        f.write(f"{m['mode']},{m['op']},{b['kernels']},{a['kernels']},{b['device_us']},{a['device_us']},{b['span_us']},{a['span_us']},{b['internal_free_us']},{a['internal_free_us']},{m['speedup_device']},{m['speedup_span']},{m['before_file']},{m['after_file']},{m['compare_file']}\n")
print(json.dumps(metrics,indent=2))
