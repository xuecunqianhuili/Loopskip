"""Reapply the R09 conclusion to the immutable, completed six-case experiment."""
from pathlib import Path
import json, hashlib, math, csv, os
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
TARGET=ROOT/'RETURN.md'
FINAL=ROOT/'checks/final_validation.json'
ORIGINAL='0ae39fc5dc0918d7e45a5c36abb2e69aa778fc24ac118187f0c3d93dee542dd7'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,text):
    tmp=ROOT/'runtime'/f'closeout_{os.getpid()}_{p.name}.tmp'
    with tmp.open('x') as f:
        f.write(text)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def main():
    rec=read(FINAL)
    assert rec['status']=='PASS' and not rec['pending_b1'] and rec['episodes']==12000
    assert rec['unique_keys']==2000 and rec['mismatched_state_or_frame']==0 and rec['waves']==3000
    assert digest(TARGET)==rec['report_sha256']
    assert digest(ROOT/'checks/stats_validation.json')==rec['stats_validation_sha256']
    assert digest(ROOT/'checks/engineering.json')==rec['engineering_sha256']
    assert digest(ROOT/'results/b1.json')==rec['b1_sha256']
    for path,h in rec['provenance'].items():assert digest(ROOT/path)==h
    for key,h in rec['tables'].items():assert digest(ROOT/f'results/{key}.csv')==h
    assert set(rec['cases'])=={m+'_'+s for m in ('B0','C','F') for s in ('42','43')}
    paired={(int(v['noise_seed']),v['comparison'],v['scope']):v for v in csv.DictReader((ROOT/'results/paired.csv').open())}
    suites=('libero_spatial','libero_object','libero_goal','libero_10')
    required={(s,t,i) for s in suites for t in range(10) for i in range(50)}
    signatures={};cases={};summary={}
    for k in rec['cases']:
        path=ROOT/'results'/k/'episodes.jsonl'
        assert digest(path)==rec['episodes_sha256'][k]
        rows={}
        with path.open() as f:
            for line in f:
                r=json.loads(line)
                key=r['suite'],r['task_id'],r['episode']
                assert key not in rows and r['case']==k and type(r['success']) is bool
                assert r['protocol_sha256']==rec['protocol_sha256'] and r['topology_sha256']==rec['topology_sha256']
                ref=tuple(r[c] for c in ('initial_state','first_frame_sha256','slot','wave','gpu','worker'))
                assert signatures.setdefault(key,ref)==ref
                rows[key]=int(r['success'])
        assert set(rows)==required
        cases[k]=rows
        summary[k]=[sum(v for key,v in rows.items() if key[0]==s) for s in suites]
    assert summary==dict(B0_42=[491,490,485,467],C_42=[489,495,490,472],F_42=[489,494,490,467],
                         B0_43=[487,496,480,468],C_43=[488,495,486,466],F_43=[487,496,488,469])
    pairs={}
    for seed in (42,43):
        for comp in ('F-C','F-B0','C-B0'):
            a,b=[cases[f'{m}_{seed}'] for m in comp.split('-')]
            d=Counter((a[k],b[k]) for k in required)
            w,l=d[1,0],d[0,1]
            p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
            expected=paired[seed,comp,'all']
            assert (w,l,d[1,1],d[0,0],w-l)==tuple(int(expected[k]) for k in ('W','L','both_success','both_failure','net'))
            assert math.isclose(float(expected['mcnemar_p']),p,abs_tol=1e-14)
            pairs[f'{comp}_{seed}']=[w,l,p]
    assert [(float(paired[s,'F-C','all']['ci95_lo_pp']),float(paired[s,'F-C','all']['ci95_hi_pp'])) for s in (42,43)]==[(-1.05,.45),(-.5,1.)]
    assert pairs['F-C_42'][:2]==[25,31] and pairs['F-C_43'][:2]==[32,27]
    outcomes=Counter((cases['F_42'][k]-cases['C_42'][k],cases['F_43'][k]-cases['C_43'][k]) for k in required)
    assert outcomes[1,1]==5 and outcomes[-1,-1]==3 and outcomes[1,-1]+outcomes[-1,1]==4
    assert sum(outcomes[x,0] for x in (1,-1))==44 and sum(outcomes[0,x] for x in (1,-1))==47
    for group,mse in [('C',.582613),('F',.511906)]:
        probe=read(ROOT/f'checks/probe_{group}_ep3.json')
        assert round(probe['train_future_mse'],6)==mse
    assert read(ROOT/'checks/G2.json')['arms']['C']['future_gradient']==0
    original=HERE/'RETURN.original.md'
    old=HERE/'final_validation.original.json'
    if not original.exists():
        assert digest(TARGET)==ORIGINAL
        os.link(TARGET,original)
    if not old.exists():
        assert rec['report_sha256']==ORIGINAL
        os.link(FINAL,old)
    assert digest(original)==ORIGINAL==read(old)['report_sha256']
    assert read(old)['episodes_sha256']==rec['episodes_sha256'] and read(old)['tables']==rec['tables']
    base=original.read_text()
    scores=base[base.index('|噪声|策略|成功 / 2,000'):base.index('|噪声|F−C 的 W/L/p')].strip()
    details=base[base.index('## 收益与退化分布'):base.index('## 结论边界和下一步')].strip()
    details=details.replace('Long 相对C 出现退化。','Long 比 C 少 5 局。')
    details=details.replace('固定 80 窗口的物理动作指标取 N5 EMA，未来误差和梯度比取训练态，仅作诊断。N2 诊断与逐维误差保存在 checks/probe_*.json。','固定 80 个训练窗口的物理动作指标取 N5 EMA，未来误差和梯度比取训练态。表中 C 的非零梯度比来自[探针](src/train09.py#L52)临时使用 [F 的回传路径](src/gates09.py#L100)测得的反事实值。实际训练中 C 在 [h4 处断开梯度](src/policy09.py#L203)，[隔离测试](checks/G2.json)确认未来损失对 C 的 LoRA 梯度为零。N2 诊断与逐维误差保存在 `checks/probe_*.json`。')
    text=(HERE/'conclusion.md').read_text().replace('<!--SCORES-->',scores).replace('<!--DETAILS-->',details)
    assert text.count('## 收益与退化分布')==1 and text.count('|噪声|策略|成功 / 2,000')==1
    assert '<!--' not in text
    if TARGET.read_text()!=text:
        assert digest(TARGET)==ORIGINAL or digest(TARGET)==read(HERE/'verification.json')['report_sha256']
        save(TARGET,text)
    record=dict(rec,report_sha256=digest(TARGET))
    if record!=rec:save(FINAL,json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    assert read(FINAL)==record and digest(TARGET)==record['report_sha256']
    receipt=dict(status='PASS',original=ORIGINAL,report_sha256=digest(TARGET),original_validation=digest(old),validation_sha256=digest(FINAL),
        cases=summary,pairs=pairs,episodes=12000,keys=2000,signature_disagreements=0,template=digest(HERE/'conclusion.md'),script=digest(Path(__file__)))
    save(HERE/'verification.json',json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(receipt)
if __name__=='__main__':main()
