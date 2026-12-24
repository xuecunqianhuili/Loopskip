"""Assemble the v1.5.1 runtime tree with byte-checked local blobs and upstream fallbacks."""
from pathlib import Path
import concurrent.futures, json, hashlib, subprocess

OUT=Path(__file__).resolve().parents[1]
SUITE=OUT/'vendor/gr1/robosuite'
SEARCH=(SUITE,Path('/home/jmguo/miniconda3/envs/loopskip/lib/python3.10/site-packages'),OUT.parents[1]/'simulator/robosuite')
REV='a071383d53568ab798eb315c0e95357911be922d'

def verified(p,e):
    return (p.is_file() and p.stat().st_size==e['size'] and
            hashlib.sha1(f"blob {e['size']}\0".encode()+p.read_bytes()).hexdigest()==e['sha'])

def copy(e):
    path=e['path']
    target=SUITE/path
    if target.exists() and not verified(target,e):
        raise ValueError(f'{target} is not a v1.5.1 blob')
    for root in SEARCH:
        if verified(root/path,e):
            if root==SUITE: return
            target.parent.mkdir(exist_ok=True,parents=True)
            stage=target.with_suffix(target.suffix+'.part')
            stage.write_bytes((root/path).read_bytes())
            if not verified(stage,e): raise ValueError(path)
            stage.replace(target)
            return
    print('missing locally',path,flush=True)
    target.parent.mkdir(exist_ok=True,parents=True)
    stage=target.with_suffix(target.suffix+'.part')
    subprocess.run(['curl','-fsSL','--retry','4','--max-time','90','-o',str(stage),
                    f'https://raw.githubusercontent.com/ARISE-Initiative/robosuite/{REV}/{path}'],check=True)
    if not verified(stage,e): raise ValueError(path)
    stage.replace(target)

def main():
    doc=json.loads((OUT/'review/gr1_robosuite_tree.json').read_text())
    if doc['sha']!=REV or doc['truncated']: raise ValueError('bad robosuite revision or manifest')
    wanted=[e for e in doc['tree'] if e['type']=='blob' and (e['path'].startswith('robosuite/') or e['path'] in ('README.md','setup.py','pyproject.toml','LICENSE'))]
    with concurrent.futures.ThreadPoolExecutor(4) as pool: list(pool.map(copy,wanted))
    print('verified upstream robosuite', REV, len(wanted), 'blobs', flush=True)
if __name__=='__main__': main()
