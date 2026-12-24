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
    path=R/'plans/r03.json'
    if path.exists():
        assert (R/'raw/plan.sha256').read_text().strip()=='r03 '+sha(path)
        check(json.loads(path.read_text()))
        return
    assert not list((R/'recordings').rglob('*.sqlite'))
    src=F/'plans/j32.json'
    assert sha(src)=='ce1124cc497e92290fc7707db2faa8d7195dc4f12eeed9efe0ea274f3aec53ad'
    pl=json.loads(src.read_text())
    pl.update(name='r03',method='跨规划夹爪换向保护',parent_plan=sha(src),created=time.time(),devices=json.loads((R/'raw/devices.json').read_text()))
    for k,h in pl['source_files'].items():
        assert sha(F/k)==h,k
        if k not in ['work/loopskip/wam/batched.py','work/loopskip/wam/harness.py']:
            assert sha(R/k)==h,k
    for k in ['work/loopskip/wam/anticipate.py','work/loopskip/wam/batched.py','work/loopskip/wam/harness.py','devices.py','mapping.py','fullbench.py','evaluator.py','env.sh','METHOD.md','work/outputs/libero_config/config.yaml','work/scripts/wam_libero/accelerated_env.sh','work/scripts/wam_libero/harness_env.sh']:
        pl['source_files'][k]=sha(R/k)
    for arg,val in [('--out',str(R/'results/r03')),('--tag','r03')]:
        pl['argv'][pl['argv'].index(arg)+1]=val
    for job in pl['tasks']:job['eval_id']=uuid.uuid4().hex
    pl['weights']={k:v for k,v in pl['weights'].items() if 'h8_e8' not in k}
    assert len(pl['weights'])==4 and pl['weights'][str(Path(pl['checkpoint']).relative_to(P))]==pl['student_sha256']
    assert pl['weights'][str(Path(pl['router']).relative_to(P))]==pl['router_sha256']
    check(pl)
    with path.open('x') as f:json.dump(pl,f,indent=2,ensure_ascii=False)
    (R/'raw/plan.sha256').write_text('r03 '+sha(path)+'\n')
    (R/'raw/weights.sha256').write_text(''.join(f'{v}  {P/k}\n' for k,v in pl['weights'].items()))
    print(sha(path))
if __name__=='__main__':main()
