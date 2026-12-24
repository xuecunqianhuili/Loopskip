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
    name=sys.argv[1]
    assert name in ['P1','E1','E2','E3']
    path=R/f'plans/{name}.json'
    index=R/'raw/plan.sha256'
    if path.exists():
        assert dict(line.split() for line in index.read_text().splitlines())[name]==sha(path)
        check(json.loads(path.read_text()))
        return
    assert not list((R/'recordings'/name).rglob('*.sqlite'))
    src=F/'plans/j32.json'
    assert sha(src)=='ce1124cc497e92290fc7707db2faa8d7195dc4f12eeed9efe0ea274f3aec53ad'
    pl=json.loads(src.read_text())
    joint=name=='E3'
    mode='router' if joint else '4' if name=='E2' else '6'
    ck=Path(pl['checkpoint']) if name=='P1' else R/'training/checkpoints/epoch_10.pt'
    r=R/'router/joint.pt' if joint else None
    ckhash=pl['student_sha256'] if name=='P1' else sha(ck)
    pl.update(name=name,mode=mode,step=4340 if name=='P1' else 21700,checkpoint=str(ck),student_sha256=ckhash,
              router=str(r) if joint else None,router_sha256=sha(r) if joint else None,
              video_mode='auto' if joint else 'full30',parent_plan=sha(src),created=time.time(),
              devices={k:v for k,v in json.loads((R/'raw/devices.json').read_text()).items() if int(k)<7})
    for k,h in pl['source_files'].items():
        assert sha(F/k)==sha(R/k)==h,k
    for k in ['controller.py','worker.sh','devices.py','mapping.py','fullbench.py','evaluator.py','env.sh','freeze.py',
              'work/outputs/libero_config/config.yaml','work/scripts/wam_libero/accelerated_env.sh','work/scripts/wam_libero/harness_env.sh']:
        pl['source_files'][k]=sha(R/k)
    argv=pl['argv']
    i=argv.index('--router')
    if joint:argv[i+1]=str(r)
    else:del argv[i:i+2]
    for arg,val in [('--out',str(R/'results'/name)),('--tag',name),('--mode',mode),('--video-mode',pl['video_mode']),('--checkpoint',str(ck))]:
        argv[argv.index(arg)+1]=val
    for job in pl['tasks']:job['eval_id']=uuid.uuid4().hex
    pl['weights']={k:v for k,v in pl['weights'].items() if k.endswith(('dataset_stats.json','_VAE.pth'))}
    assert len(pl['weights'])==2
    pl['weights'][str(ck.relative_to(P))]=ckhash
    if joint:
        assert (R/'router/verified.json').is_file()
        pl['weights'][str(r.relative_to(P))]=pl['router_sha256']
    check(pl)
    with path.open('x') as f:json.dump(pl,f,indent=2,ensure_ascii=False)
    with index.open('a') as f:print(name,sha(path),file=f)
    (R/f'raw/{name}_weights.sha256').write_text(''.join(f'{v}  {P/k}\n' for k,v in pl['weights'].items()))
    print(sha(path))
if __name__=='__main__':main()
