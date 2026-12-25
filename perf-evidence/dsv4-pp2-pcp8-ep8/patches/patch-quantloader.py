from pathlib import Path
import shutil
p=Path('/sgl-workspace/sglang/python/sglang/srt/model_loader/weight_utils.py')
orig=p.with_name('weight_utils.py.before_dsv4_new_weight')
if not orig.exists(): shutil.copy2(p,orig)
text=orig.read_text()
old='''        modelslim_config_incomplete = model_config.quantization == "modelslim" and not (
            hf_quant_config.keys() - {"quant_method"}
        )'''
new='''        # An ascend W8A8_MXFP8 config.json only carries a summary; the
        # per-layer description is in quant_model_description.json.
        modelslim_has_per_layer = any(
            str(key).endswith(".weight") for key in hf_quant_config
        )
        modelslim_config_incomplete = (
            model_config.quantization == "modelslim"
            and (not (hf_quant_config.keys() - {"quant_method"}) or not modelslim_has_per_layer)
        )'''
assert old in text
text=text.replace(old,new)
compile(text,str(p),'exec')
p.write_text(text)
print('patched',p)
