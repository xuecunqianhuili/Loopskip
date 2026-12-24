"""Read directory metadata only, never the contents of the demonstration dataset."""
import concurrent.futures, json, runpy, subprocess
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]
cfg=runpy.run_path(str(OUT.parents[1]/'third_git/LoopedWAM/src/loopedwam/data/robocasa_gr1.py'))
repo,rev=cfg['DATASET_REPO'],cfg['DATASET_REVISION']

def treesize(folder):
    url=f'https://huggingface.co/api/datasets/{repo}/treesize/{rev}/{folder}'
    row=json.loads(subprocess.check_output(['curl','-fsSL','--retry','3','--retry-all-errors','--max-time','30',url]))
    if row['path'].strip('/')!=folder or row['size']<=0: raise RuntimeError(row)
    return dict(folder=folder,bytes=row['size'],source=url)

with concurrent.futures.ThreadPoolExecutor(4) as pool: rows=list(pool.map(treesize,cfg['GR1_FOLDERS']))
size=sum(r['bytes'] for r in rows)
print(len(rows), size)
(OUT/'review/gr1_inventory.json').write_text(json.dumps(dict(repo=repo,revision=rev,bytes=size,folders=rows),indent=2))
