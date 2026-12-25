from pathlib import Path
import shutil
p=Path('/sgl-workspace/sglang/python/sglang/srt/model_loader/utils.py')
orig=p.with_name('utils.py.before_serial_load')
if not orig.exists(): shutil.copy2(p,orig)
text=orig.read_text()
old='''    return device.type == "cpu"\n\n\ndef maybe_executor_submit'''
new='''    # Serialize NPU H2D copies; concurrent copies trigger driver 507899.\n    return False\n\n\ndef maybe_executor_submit'''
assert old in text
text=text.replace(old,new)
compile(text,str(p),'exec')
p.write_text(text)
print('patched',p)
