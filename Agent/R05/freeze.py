import json,time,uuid,hashlib,sys
from pathlib import Path
R=Path(__file__).resolve().parent
F=R.parent/'FullEval'
P=R.parents[1]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda:f.read(8388608),b''):h.update(part)
    return h.hexdigest()
def check(pl):
    assert all(sha(R/k)==h for k,h in pl['source_files'].items())
    assert all(sha(k)==h for m in ('harness_files','text') for k,h in pl[m].items())
    for k,h in pl['weights'].items():
        assert sha(P/k)==h,k
    print('checked',len(pl['weights']),'weights/stats,',len(pl['text']),'text,',len(pl['source_files']),'sources,',len(pl['harness_files']),'harness')
def main():
    import re
    name=sys.argv[1]
    assert re.fullmatch('[A-Z][A-Za-z0-9_]*',name)
    path=R/f'plans/{name}.json'
    index=R/'raw/plan.sha256'
    if path.exists():
        assert dict(line.split() for line in index.read_text().splitlines())[name]==sha(path)
        check(json.loads(path.read_text()))
        return
    assert not list((R/'recordings'/name).rglob('*.sqlite'))
    options=[d for d in json.loads((R/'history.json').read_text())['decisions'] if d['name']==name]
    opt,=options
    old=R.parent/'R04'
    mode=opt['mode']
    src=old/'plans'/({'router':'E3','6':'E1','4':'E2'}[mode]+'.json')
    pl=json.loads(src.read_text())
    assert sha(src)==json.loads((old/'manifest.json').read_text())['evaluations'][src.stem]['plan_sha256']
    assert pl['student_sha256'].startswith('e61cacd7ad90') and (mode!='router' or pl['router_sha256'].startswith('8555c50cb221'))
    assert pl['H']==32 and pl['step']==21700 and pl['seed']==42
    pl.update(name=name,mode=mode,parent=opt['parent'],E=opt['E'],N=opt['N'],pool_prefix=10,variant=opt.get('variant'),options=opt.get('options',{}),intervention=opt['intervention'],r04_plan=sha(src),created=time.time(),
              devices={k:v for k,v in json.loads((R/'raw/devices.json').read_text()).items() if int(k)<7})
    argv=pl['argv']
    for flag,value in (('--out',str(R/'results'/name)),('--tag',name),('--steps',str(pl['N']))):
        argv[argv.index(flag)+1]=value
    for job in pl['tasks']:job['eval_id']=uuid.uuid4().hex
    for k,h in pl['source_files'].items():
        if k.startswith('work/') and 'config.yaml' not in k:assert sha(R/k)==h,k
        else:pl['source_files'][k]=sha(R/k)
    for k in ['supervise.py','launch.sh','precheck.py']+(['variants/'+pl['variant']+'.py'] if pl['variant'] else []):
        pl['source_files'][k]=sha(R/k)
    check(pl)
    with path.open('x') as f:json.dump(pl,f,indent=2,ensure_ascii=False)
    with index.open('a') as f:print(name,sha(path),file=f)
    print(name,sha(path))
if __name__=='__main__':main()
