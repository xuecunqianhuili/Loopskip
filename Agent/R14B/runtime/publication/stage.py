from pathlib import Path
import subprocess, os, json, sys
from collections import Counter
d=Path('Agent/R14B/runtime/publication')
picks=(d/'selected.txt').read_text().splitlines()+['Agent/R14B/src/delivery.ready']
omit=['Agent/R02/raw/tmp/bench_patch.py','Agent/R08B_32x10/return.md','Agent/R08B_32x10/review/b4_snapshot/return.md','Agent/R09/return.md']
files=sorted(f for f in picks if f not in omit)
assert len({f.casefold() for f in files})==len(files)
assert all(f.startswith('Agent/') and Path(f).is_file() and Path(f).resolve()==Path.cwd()/f and not any(k.startswith('.') for k in Path(f).parts) for f in files)
assert len(set(f.split('/')[1] for f in files))==22
def git(*args,inp=None):
 return subprocess.check_output(['git',*args],input=inp)
assert git('rev-parse','HEAD').strip()==b'2118c4f910db61467660294d6a869f0e228e1e58'
assert git('status','--porcelain')==b''
oids=git('hash-object','-w','--stdin-paths',inp=('\n'.join(files)+'\n').encode()).decode().splitlines()
blobmap={p:b for p,b in zip(files,oids,strict=True)}
(d/'staged.json').write_text(json.dumps(blobmap,indent=2))
index=''.join(('100755' if os.stat(p).st_mode&0o100 else '100644')+f' {b}\t{p}\n' for p,b in blobmap.items()).encode()
git('update-index','--add','--index-info',inp=index)
assert set(git('diff','--cached','--name-only','--diff-filter=A').decode().splitlines())==set(files)
assert not git('diff','--cached','--name-only','--diff-filter=ad')
print('verified',len(files),len(set(oids)),'unique blobs',len(set(f.split('/')[1] for f in files)),'experiments')
