from pathlib import Path
import os,stat,collections,sys,re
D=Path('Agent/R14B/runtime/publication')
exts=collections.defaultdict(list); dirs=collections.defaultdict(list)
ignored=set('replicas cache runtime .git .cache .pytest_cache .ruff_cache __pycache__ .mypy_cache .venv third_git checkpoints simulator vendor env home outputs data videos logs tmp recordings libero_config weights raw predictions features labels evidence dry rejected'.split())
for dp,ds,fs in os.walk('Agent'):
    ds[:]=sorted(x for x in ds if x not in ignored and not x.startswith('.') and not os.path.islink(os.path.join(dp,x)))
    here=Path(dp)
    for f in sorted(fs):
        p=here/f
        if p.is_symlink() or not p.is_file():continue
        n=p.stat().st_size
        exts[p.suffix].append((p,n))
        dirs['/'.join(p.parts[2:3]) if len(p.parts)>3 else 'top'].append((p,n))
with (D/'inventory.txt').open('w') as fh:
    for ext in sorted(exts):
        for p,n in exts[ext]:print(n,p,sep='\t',file=fh)
for d in (exts,dirs):
 print([(k,len(v),round(sum(n for _,n in v)/1048576,1)) for k,v in sorted(d.items(),key=lambda v:-len(v[1]))][:55])
