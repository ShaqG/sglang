from pathlib import Path
import shutil
p=Path('/sgl-workspace/sglang/python/sglang/srt/layers/quantization/modelslim/modelslim.py')
orig=p.with_name('modelslim.py.before_dsv4_new_weight')
if not orig.exists():
    shutil.copy2(p, orig)
text=orig.read_text()
needle='        if w13_scheme_name is None:\n            # Build a helpful error message listing all attempted key patterns\n'
insert='''        if w13_scheme_name is None:
            # DeepSeek V4 checkpoints may describe experts as
            # layers.N.ffn.experts.0.w1/w2/w3, while runtime modules use
            # model.layers.N.mlp.experts. Match by layer and projection name.
            import re
            layer_match = re.search(r"(?:^|\\.)layers\\.(\\d+)\\.", prefix)
            if layer_match is not None:
                layer_idx = layer_match.group(1)
                expert_re = re.compile(
                    rf"(?:^|\\.)layers\\.{layer_idx}\\.(?:ffn|mlp|block_sparse_moe)\\.experts\\.0\\.(w1|w3|w2|gate_proj|up_proj|down_proj)\\.weight$"
                )
                expert_entries = {}
                for key, value in self.quant_description.items():
                    match = expert_re.search(key)
                    if match:
                        expert_entries[match.group(1)] = (key, value)
                w1 = expert_entries.get("w1") or expert_entries.get("gate_proj")
                w3 = expert_entries.get("w3") or expert_entries.get("up_proj")
                w2 = expert_entries.get("w2") or expert_entries.get("down_proj")
                if w1 and w3 and w2 and w1[1] == w3[1]:
                    w13_scheme_name = w1[1]
                    w2_scheme_name = w2[1]
                    resolved_prefix = prefix
                elif w13_scheme_name is None:
                    samples = [k for k in self.quant_description if ".experts.0." in k][:8]
                    logger.error(
                        "ModelSlim expert lookup debug prefix=%s layer=%s description_size=%s expert0_samples=%s",
                        prefix, layer_idx, len(self.quant_description), samples,
                    )

            # Build a helpful error message listing all attempted key patterns
'''
assert needle in text
text=text.replace(needle, insert)
compile(text,str(p),'exec')
p.write_text(text)
print('patched',p)
