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
    path=R/'plans/comp.json'
    if path.exists():
        assert (R/'raw/plan.sha256').read_text().strip()=='comp '+sha(path)
        check(json.loads(path.read_text()))
        return
    assert not list((R/'recordings').rglob('*.sqlite'))
    src=F/'plans/j32.json'
    assert sha(src)=='ce1124cc497e92290fc7707db2faa8d7195dc4f12eeed9efe0ea274f3aec53ad'
    pl=json.loads(src.read_text())
    pl.update(name='comp',method='两步选挡条件下的动作特征残差补偿',parent_plan=sha(src),created=time.time(),devices=json.loads((R/'raw/devices.json').read_text()))
    for k,h in pl['source_files'].items():
        assert sha(F/k)==h,k
        if k not in ['work/loopskip/wam/batched.py','work/loopskip/wam/model.py']:
            assert sha(R/k)==h,k
    for k in ['features.py','fit.py','extract.sh','fit_check.sh','training/metrics.json','training/split.json','training/frozen_head.pt','raw/pre32.json','worker.sh','controller.py','supervise.py','precheck.py','work/loopskip/wam/compensation.py','work/loopskip/wam/batched.py','work/loopskip/wam/model.py','devices.py','mapping.py','fullbench.py','evaluator.py','env.sh','METHOD.md','work/outputs/libero_config/config.yaml','work/scripts/wam_libero/accelerated_env.sh','work/scripts/wam_libero/harness_env.sh']:
        pl['source_files'][k]=sha(R/k)
    for arg,val in [('--out',str(R/'results/comp')),('--tag','comp')]:
        pl['argv'][pl['argv'].index(arg)+1]=val
    for job in pl['tasks']:job['eval_id']=uuid.uuid4().hex
    pl['weights']={k:v for k,v in pl['weights'].items() if 'h8_e8' not in k}
    assert len(pl['weights'])==4 and pl['weights'][str(Path(pl['checkpoint']).relative_to(P))]==pl['student_sha256']
    assert pl['weights'][str(Path(pl['router']).relative_to(P))]==pl['router_sha256']
    pl['adapter_sha256']=sha(R/'training/adapter.pt')
    pl['weights'][str((R/'training/adapter.pt').relative_to(P))]=pl['adapter_sha256']
    test=json.loads((R/'raw/pre32.json').read_text())
    assert test['adapter_sha256']==pl['adapter_sha256']==json.loads((R/'training/metrics.json').read_text())['sha256']
    assert test['queues']['4']['buffer_exact'] and test['comparisons']['zero_init']['max_abs']['norm']==0 and test['comparisons']['same_inputs']['route_changes']==0
    check(pl)
    with path.open('x') as f:json.dump(pl,f,indent=2,ensure_ascii=False)
    (R/'raw/plan.sha256').write_text('comp '+sha(path)+'\n')
    (R/'raw/weights.sha256').write_text(''.join(f'{v}  {P/k}\n' for k,v in pl['weights'].items()))
    print(sha(path))
if __name__=='__main__':main()
