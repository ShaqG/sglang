#!/usr/bin/env python3
"""Deterministic DeepSeek-V4-Flash 1M/1K dataset generator.

This reproduces the 22-request cold workload used in the Ascend 950DT benchmark.
Each item is deterministic from (seed, index), contains exactly 1,000,000 input
token IDs and a unique needle for retrieval verification, and is designed for
streaming /generate with max_new_tokens=1024, temperature=0, ignore_eos=true.
"""
import argparse, hashlib, json, random
from pathlib import Path
from tokenizers import Tokenizer

MODEL = Path('/mnt/weight/HF-DeepSeek-V4-Flash/DeepSeek-V4-Flash-BF16-W8A8-MXFP8')

def build(tok, length, out, seed, index):
    r = random.Random(seed + index)
    code = str(r.randint(10000000, 99999999))
    depth = [.48, .05, .93, .29, .76][index % 5]
    key = 'Juniper-' + str(r.randint(1000, 9999))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    bos = '<｜begin▁of▁sentence｜>'
    prefix = enc(bos + '<｜User｜>Read these field notes and answer the question at the end.\nArchive ' + str(seed + index) + '\n')
    needle = enc('\nIMPORTANT. The unique verification code for project ' + key + ' is ' + code + '. Remember this exact code.\n')
    suffix = enc('\nWhat is the unique verification code for project ' + key + '? Start with the eight digits on a separate line. Then write a detailed field manual in English on how to monitor water quality in rivers. Give 40 numbered sections of at least 80 words each, covering equipment, safety, methods, analysis and reporting. Do not repeat sections.<｜Assistant｜></think>')
    room = length - len(prefix) - len(needle) - len(suffix)
    nouns = 'river creek delta wetland marsh pond stream canal lake spring brook pool'.split()
    zones = 'north south west east central upper lower outer'.split()
    cond = ['flowing gently','undisturbed','clear after the storm','slightly cloudy','partially shaded','running slowly','shallow in places','cold and still','dotted with water lilies','bordered by willows']
    rows = []
    for j in range(96):
        s = f"Station {j+1}, {r.choice(zones)} {r.choice(nouns)}. The water was {r.choice(cond)}. The field team recorded {r.randint(6,29)} degrees and a depth of {r.randint(16,194)} cm. A sample was collected for analysis.\n"
        rows.append(enc(s))
    data = []
    while len(data) < room:
        r.shuffle(rows)
        for row in rows:
            data.extend(row)
            if len(data) >= room: break
    pos = round(room * depth)
    ids = prefix + data[:pos] + needle + data[pos:room] + suffix
    assert len(ids) == length
    return ids, {'index': index, 'seed': seed + index, 'needle': code, 'position': len(prefix)+pos}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=241700)
    p.add_argument('--count', type=int, default=22)
    p.add_argument('--length', type=int, default=1000000)
    p.add_argument('--out', type=int, default=1024)
    p.add_argument('--output', type=Path, default=Path('dataset_manifest.jsonl'))
    a = p.parse_args()
    tok = Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    with a.output.open('w', encoding='utf-8') as f:
        for i in range(a.count):
            ids, meta = build(tok, a.length, a.out, a.seed, i)
            meta['input_tokens'] = len(ids)
            meta['body_sha256'] = hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
            f.write(json.dumps(meta, ensure_ascii=False) + '\n')
if __name__ == '__main__': main()
