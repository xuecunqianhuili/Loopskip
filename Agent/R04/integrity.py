"""Read-only digest check, including archived weights, recorded SQL and summaries."""
from freeze import R,sha
from evaluator import read
from pathlib import Path
import csv
def main():
    a=read(R/'manifest.json')
    checks={}
    def add(path,digest):
        path=R/path
        assert checks.setdefault(path,digest)==digest,path
    for key in ('code_sha256','artifacts_sha256'):
        for f,s in a[key].items():add(f,s)
    for item in a['training']:
        for f in ['resume','ema']:add(item[f],item[f+'_sha256'])
    add('router/joint.pt',a['router']['sha256'])
    for f in (R/'router/shards').glob('*.json'):add(f.with_suffix('.pt'),read(f)['sha256'])
    for item in csv.DictReader((R/'raw_index.csv').open()):
        for k in ('sqlite','task_json','aggregate'):add(item[k],item[k+'_sha256'])
    detail=read(R/'audit.json')
    for k in ('P1','E1','E2','E3','j32','Ka4'):
        item=detail[k]
        add(item['summary'],item['summary_sha256'])
    for path,h in checks.items():
        if sha(path)!=h:raise ValueError(str(path))
    print('verified',len(checks),'files')
if __name__=='__main__':main()
