"""Pin imports, verify native queues, and create the record index."""
import hashlib,sys,os,platform,json,sqlite3,time,csv,subprocess,inspect
from pathlib import Path
import torch,numpy as np
import loopskip.wam.model,loopskip.wam.harness,loopskip.wam.eval_libero,loopskip.wam.policy,loopskip.wam.batched
import loopedwam.models.loop_mot, vla_eval, vla_eval.model_servers.predict
from bench_query import native
R=Path(os.environ['R']);W=R/'work';P=Path(os.environ['PARENT']);H=Path(os.environ['WAM_HARNESS_ROOT'])
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(2**20),b''):h.update(x)
    return h.hexdigest()
def git(where,*args):
    return subprocess.check_output(['git','-C',str(where),*args],text=True).strip()
def census():
    d={}
    for tag in ['B1','B2','B1warm']:
        f=R/'raw/bench'/tag
        plan,path,items,rows,errors=native(f)
        assert len(rows)==len(items)==2 and all(x['done'] for x in items)
        with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as con:
            assert con.execute('pragma quick_check').fetchone()[0]=='ok'
        report=read(f/'verified.json')
        assert report['errors']==len(errors)==0
        keys=[]
        for j,row in rows.items():
            job=plan['jobs'][j]
            dest=f/"tasks"/job["suite"]/f'task{job["task_id"]:02}.json'
            ep=read(dest)['episodes'][0]
            assert ep['success']==row['metrics']['success'] and ep['steps']==row['steps']
            assert ep['initial_state_sha256']==row['metrics']['initial_state_sha256']
            keys.append(dict(suite=job['suite'],task=job['task_id'],init=row['episode_id'],hash=ep['initial_state_sha256'],
                steps=ep['steps'],success=ep['success'],task_json=str(dest),step_jsonl=str(f/row['jsonl_path']),plan_jsonl=str(f/'plans.jsonl')))
        assert len({(x['suite'],x['task'],x['init']) for x in keys})==2
        d[tag]=dict(plan=str(f/'plan.json'),eval_id=plan['eval_id'],sqlite=str(path),queue_sha256=sha(path),
            episodes=keys,valid=len(keys),wall=report['wall_s'],h=report['episodes_h'])
    assert len({i['eval_id'] for i in d.values()})==3
    for i in (0,1): assert len({r['episodes'][i]['hash'] for r in d.values()})==1
    return d
if __name__=='__main__':
    refs=[loopskip.wam.model,loopskip.wam.harness,loopskip.wam.eval_libero,loopskip.wam.batched,loopskip.wam.policy,
        loopedwam.models.loop_mot,vla_eval,vla_eval.model_servers.predict]
    imports={k.__name__:dict(path=k.__file__,sha256=sha(Path(k.__file__))) for k in refs}
    assert all(Path(k.__file__).is_relative_to(W) for k in refs[:-2])
    assert all(Path(k.__file__).is_relative_to(H) for k in refs[-2:])
    assets={filename:h for h,filename in (line.split('  ',1) for line in (R/'raw/weights.sha256').read_text().splitlines())}
    runs=census()
    with (R/'harness_benchmark.csv').open() as f:
        vals=list(csv.DictReader(f))
        assert len(vals)==3
        for row in vals:
            item=runs[row['name']]
            assert int(row['valid'])==item['valid'] and item['eval_id']==row['eval_id']
            assert abs(float(row['episodes_h'])-item['valid']*3600/item['wall'])<1e-8
    hist=P/'experiments/2026-12-15/03-layer-skip'
    snapshots=sorted((R/'raw').glob('original_*.json'))
    records=[*R.glob('*.csv'),*R.glob('*.py'),*R.glob('*.diff'),*R.glob('*.sh'),*R.glob('rejected/*.py'),R/'freeze.json',R/'split.json',R/'summary.json',
        *W.glob('*.py'),*W.glob('loopskip/**/*.py'),*W.glob('third_git/LoopedWAM/src/**/*.py'),
        *(R/'raw').glob('*/*.npz'),*snapshots,*(R/'raw/bench').glob('**/*.json*')]
    sourcehash={str(p.relative_to(R)):sha(p) for p in records}
    cfg=read(R/'freeze.json')
    for key,h in cfg['sha'].items():
        p=Path(key)
        if key=='route.py':p=R/'rejected'/key
        assert sha(p)==h
    manifest=dict(root=str(R),timestamp=time.strftime('%FT%TZ'),parent=git(P,'rev-parse','HEAD'),parent_diff='raw/parent.diff',
      initial_snapshot=git(W,'rev-parse','a2a8dee'),commits=git(W,'log','--oneline').splitlines(),isolated=git(W,'rev-parse','HEAD'),
      upstream=git(W/'third_git/LoopedWAM','rev-parse','HEAD'),historical=dict(head=git(hist,'rev-parse','HEAD'),
      freeze=sha(hist/'runs/frozen.json'),v08=read(hist/'runs/frozen.json')['commit'],dirty=git(hist,'status','--short')),
      python=sys.executable,torch=str(torch.__version__),host=platform.node(),cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
      framework=dict(version=vla_eval.__version__,head=(H/'.git/refs/heads/main').read_text().strip()),imports=imports,
      assets=assets,protocol=dict(ema=True,identity='4d34df7d10934b7dbbf1712e11602117',step=21700,H=8,E=8,N=2,seed=42,noise='fixed cpu',normalization='min/max',
      dtype='CPU FP32; archived demo VAE and text features stored as BF16',settle=30,limit=[400,400,400,700],gpus=0),
      mechanism=dict(paths=json.loads(str(np.load(R/'raw/test/000.npz')['meta']))['plans'],freeze=cfg,decision='discard',formal_valid=0,
         formal_launch=False),benchmarks=runs,original_census=[str(s) for s in snapshots],sha256=sourcehash)
    with (R/'manifest.json').open('x') as h:json.dump(manifest,h,ensure_ascii=False,indent=2)
    print(imports)
