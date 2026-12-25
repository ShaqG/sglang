from pathlib import Path
import shutil
p=Path('/usr/local/python3.12.16/lib/python3.12/site-packages/triton/backends/ascend/utils.py')
orig=p.with_name('utils.py.before_cxx20')
if not orig.exists(): shutil.copy2(p,orig)
text=orig.read_text()
assert '"-std=c++17"' in text
text=text.replace('"-std=c++17"','"-std=c++20"')
compile(text,str(p),'exec')
p.write_text(text)
print('patched',p)
