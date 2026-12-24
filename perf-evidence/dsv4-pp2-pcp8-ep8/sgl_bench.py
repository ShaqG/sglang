#!/usr/bin/env python3
"""SGLang /generate streaming benchmark for the two-node PP2/PCP8/EP8 service."""
import argparse, asyncio, hashlib, json, math, random, re, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import aiohttp
from tokenizers import Tokenizer

p=argparse.ArgumentParser()
p.add_argument('tag')
p.add_argument('--length',type=int,default=1000000)
p.add_argument('--out',type=int,default=1024)
p.add_argument('--seed',type=int,default=241230)
p.add_argument('--count',type=int,default=1)
p.add_argument('--concurrency',type=int,default=1)
p.add_argument('--gap',type=float,default=0)
p.add_argument('--url',default='http://127.0.0.1:30000/generate')
p.add_argument('--dir',default='sgl_results')
p.add_argument('--check',action='store_true')
p.add_argument('--dry',action='store_true')
a=p.parse_args()
root=Path(a.dir); root.mkdir(exist_ok=True)
model=Path('/mnt/weight/HF-DeepSeek-V4-Flash/DeepSeek-V4-Flash-BF16-W8A8-MXFP8')
tok=Tokenizer.from_file(str(model/'tokenizer.json'))
def enc(s): return tok.encode(s,add_special_tokens=False).ids
bos='<｜begin▁of▁sentence｜>'
assert tok.encode(bos,add_special_tokens=False).ids, 'BOS tokenizer check failed'
def make(i):
    r=random.Random(a.seed+i)
    code=str(r.randint(10000000,99999999))
    depth=[.48,.05,.93,.29,.76][i%5]
    key='Juniper-'+str(r.randint(1000,9999))
    prefix=enc(bos+'<｜User｜>Read these field notes and answer the question at the end.\nArchive '+str(a.seed+i)+'\n')
    needle=enc('\nIMPORTANT. The unique verification code for project '+key+' is '+code+'. Remember this exact code.\n')
    ask='\nWhat is the unique verification code for project '+key+'? '
    if a.check:
        ask+='Reply with just the eight digits. Do not include any other text.'
    else:
        ask+='Start with the eight digits on a separate line. Then write a detailed field manual in English on how to monitor water quality in rivers. Give 40 numbered sections of at least 80 words each, covering equipment, safety, methods, analysis and reporting. Do not repeat sections.'
    suffix=enc(ask+'<｜Assistant｜></think>')
    room=a.length-len(prefix)-len(needle)-len(suffix)
    assert room>0 and a.length+a.out<=1048576
    nouns='river creek delta wetland marsh pond stream canal lake spring brook pool'.split()
    zones='north south west east central upper lower outer'.split()
    cond=['flowing gently','undisturbed','clear after the storm','slightly cloudy','partially shaded','running slowly','shallow in places','cold and still','dotted with water lilies','bordered by willows']
    rows=[]
    for j in range(96):
        s=f"Station {j+1}, {r.choice(zones)} {r.choice(nouns)}. The water was {r.choice(cond)}. The field team recorded {r.randint(6,29)} degrees and a depth of {r.randint(16,194)} cm. A sample was collected for analysis.\n"
        rows.append(enc(s))
    data=[]
    while len(data)<room:
        r.shuffle(rows)
        for row in rows:
            data.extend(row)
            if len(data)>=room: break
    pos=round(room*depth)
    ids=prefix+data[:pos]+needle+data[pos:room]+suffix
    assert len(ids)==a.length, (len(ids),a.length)
    payload={'input_ids':ids,'sampling_params':{'temperature':0,'max_new_tokens':a.out,'ignore_eos':True},'stream':True}
    wire=json.dumps(payload,separators=(',',':')).encode()
    return wire, {'index':i,'seed':a.seed+i,'needle':code,'position':len(prefix)+pos,'body_sha256':hashlib.sha256(wire).hexdigest()}
def show(v): print(json.dumps(v,ensure_ascii=False),flush=True)
async def main():
    prepared=[make(i) for i in range(a.count)]
    show({'args':vars(a),'bytes':len(prepared[0][0]),'meta':prepared[0][1]})
    if a.dry: return
    gate=asyncio.Semaphore(a.concurrency)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2400),trust_env=False) as client:
        async def one(i):
            await asyncio.sleep(i*a.gap)
            async with gate:
                wire,row=prepared[i]
                row['utc']=datetime.now(timezone.utc).isoformat()
                start=time.perf_counter(); row['start_s']=start
                stamps=[]; final_text=''; usage={}; reason=None; complete=False
                try:
                    async with client.post(a.url,data=wire,headers={'Content-Type':'application/json'}) as resp:
                        if resp.status!=200: raise RuntimeError((resp.status,(await resp.text())[:500]))
                        async for line in resp.content:
                            if not line.startswith(b'data:'): continue
                            raw=line[5:].strip()
                            if raw==b'[DONE]': complete=True; break
                            obj=json.loads(raw)
                            meta=obj.get('meta_info') or {}
                            usage=meta
                            final_text=obj.get('text',final_text)
                            n=int(meta.get('completion_tokens') or 0)
                            now=time.perf_counter()
                            if n and (not stamps or n>stamps[-1][0]):
                                stamps.append([n,now-start])
                                if len(stamps)==1: show({'index':i,'ttft_s':stamps[0][1],'prompt':meta.get('prompt_tokens')})
                            if meta.get('finish_reason') is not None: reason=meta['finish_reason']
                except Exception as e: row['error']=repr(e)
                end=time.perf_counter()
                inp=int(usage.get('prompt_tokens') or 0); out=int(usage.get('completion_tokens') or 0)
                ttft=stamps[0][1] if stamps else None
                tpot=(stamps[-1][1]-ttft)*1000/(out-1) if len(stamps)>1 and out>1 else None
                correct=bool(re.match(r'^\s*'+row['needle']+r'(?!\d)',final_text))
                if a.check: correct=final_text.strip()==row['needle']
                valid=bool(complete and reason and reason.get('type') in ('length','stop') and inp==a.length and out>0 and stamps and stamps[0][0]==1 and stamps[-1][0]==out and (a.check or out==a.out))
                row.update(end_s=end,input_tokens=inp,output_tokens=out,finish=reason,valid=valid,ttft_s=ttft,tpot_ms=tpot,correct=correct,preview=final_text[:240])
                show(row)
                (root/f'{a.tag}.{i}.json').write_text(json.dumps(dict(**row,usage=usage,text=final_text,timing=stamps),ensure_ascii=False,indent=2))
                return row
        rows=await asyncio.gather(*(one(i) for i in range(a.count)))
    elapsed=max(r['end_s'] for r in rows)-min(r['start_s'] for r in rows)
    good=[r for r in rows if r['valid'] and r['correct']]
    summary={'args':vars(a),'elapsed_s':elapsed,'input_tok_s':len(rows)*a.length/elapsed,'input_qps':len(rows)/elapsed,'output_tok_s':len(rows)*a.out/elapsed,'valid_correct':len(good),'all_valid_correct':len(good)==len(rows)}
    show(summary); (root/f'{a.tag}.json').write_text(json.dumps(dict(**summary,requests=rows),ensure_ascii=False,indent=2))
    if len(good)!=len(rows): sys.exit(2)
asyncio.run(main())
