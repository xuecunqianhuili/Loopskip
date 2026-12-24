"""Audit archived LIBERO evidence without touching controllers, GPU, simulator or live results.
Run from any directory. All writes are new files under Agent/FullEval/history/.
"""
import argparse
import csv
import json
from archive import HERE
from inventory import assets,watch,stamp
from census import verify


def write_rows(p,rows):
    with p.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default=None,help='new subdirectory under history')
    ap.add_argument('--reuse-digests',action='store_true',help='read precomputed file_hashes.sha256 instead of rehashing the large checkpoints')
    a=ap.parse_args()
    root=HERE/(a.out or ('readback_'+stamp().replace(':','')))
    assert root.resolve().is_relative_to(HERE)
    if root.exists() and (root/'counts.csv').exists():
        raise RuntimeError(f'Existing snapshot: {root}')
    cached={path:digest for digest,path in (line.split('  ',1) for line in (HERE/'file_hashes.sha256').read_text().splitlines())}
    before=watch()
    weights,summary=assets(cached if a.reuse_digests else None)
    assert {r['path']:r['sha256'] for r in weights if r['sha256']}==cached
    eps,dbs,counts,notes=verify()
    after=watch()
    summary.update(initial=before,final=after,digests='read previous pass' if a.reuse_digests else 'recalculated',**notes)
    root.mkdir(exist_ok=True)
    for name,rows in [('counts',counts),('episodes',eps),('databases',dbs),('weights',weights)]:
        write_rows(root/(name+'.csv'),rows)
    with (root/'status.json').open('x') as f:
        json.dump(summary,f,indent=2,ensure_ascii=False)
    print(root,len(eps),'episode rows',len(dbs),'databases')
    print('status',summary['native_status'],'historical processes',after['processes'])


if __name__=='__main__':
    main()
