"""Check secondary controls independently of the active FullEval campaigns."""
from collections import Counter
from statistics import mean
import json
import math

from archive import ROOT,read_json,rel,filehash
from census import csv_records
from inventory import R01,R02,ONE


def verify():
    h={}
    tables={'R01':['D','v05','v10'],'R02':['P00','P10','P01','P11']}
    for folder in (R01,R02):
        source=folder/'paired_windows.csv'
        data=[i for i in csv_records(source) if i['split']=='test']
        table=tables[folder.name]
        assert len({r['idx'] for r in data})==len(data)==(80 if folder==R01 else 640)
        tasks=Counter(x['task'] for x in data)
        assert len(set(tasks.values()))==1
        values=[min(float(i[k+'_mse']) for k in table) for i in data]
        if folder==R02:
            assert all(math.isclose(v,float(r['min_four_mse']),rel_tol=1e-6,abs_tol=1e-10) for r,v in zip(data,values))
        num=lambda k:mean(float(i[k+'_mse']) for i in data)
        h[folder.name]=dict(file=rel(source),sha256=filehash(source),n=len(data),tasks=len(tasks),
                            paths=table,oracle=mean(values),fixed={k:num(k) for k in table},A=num('A'))
        if folder==R01:
            h['R01'].update(state=num('router'),replay=num('replayed'),oracle_ac=mean(min(float(r['A_mse']),float(r['C_mse'])) for r in data))
    checks={}
    for line in (ONE/'sources.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        if '/loopskip/wam/' not in name: continue
        f=(ONE/name).resolve()
        checks[rel(f)]={'then':digest,'now':filehash(f)}
    h['01_sources']=checks
    h['R02_jointfull']={}
    for f in sorted((R02/'raw/bench').glob('jointfull_*/plan.json')):
        plan=read_json(f)
        assert {j['policy'] for j in plan['jobs']}=={'JointFull'}
        assert plan['thresholds']==[.08,.16,.12] and plan['fixed_noise']
        p=R02/'work/r02_infer.py'
        assert plan['sources'][str(p)]==filehash(p)
        h['R02_jointfull'][rel(f)]={'sha256':filehash(f),'job':plan['jobs'],'eval_id':plan['eval_id']}
    assert len(h['R02_jointfull'])==3
    return h


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    print(json.dumps(verify(),indent=2))
