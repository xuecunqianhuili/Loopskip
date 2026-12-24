"""Build the final reproducibility index. Require complete runs and a verified training chain."""
import json, pathlib, subprocess, hashlib, os, csv, time
from pathlib import Path
from freeze import R, F, P, sha,check
from evaluator import read,save,plan
HARNESS=Path('/home/shared/RoboSIM/vla-evaluation-harness')
def file_sha(p):
    return {str(x.relative_to(R)):sha(x) for x in sorted(set(p)) if x.is_file()}
def hash_globs(specs):
    return file_sha(p for spec in specs for p in R.glob(spec))
def rev(p):
    return subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()
def main():
    groups=('P1','E1','E2','E3')
    stages=['P1','train','router','E1','E2','E3']
    runs=[read(p) for p in sorted((R/'raw').glob('run_*.json'))]
    assert all(any(a['name']==stage and a['exit_code']==0 for a in runs) for stage in stages)
    info=read(R/'audit.json')
    indices=read(R/'training/checkpoint_index.json')
    source=read(R/'training/source_validation.json')
    joint=read(R/'router/verified.json')
    assert [k['epoch'] for k in indices]==list(range(2,11))
    assert joint['checkpoint_sha256']==indices[-1]['ema_sha256']
    assert joint['joint_sha256']==plan('E3')['router_sha256']
    assert indices[0]['ema_sha256']==source['ema_sha256']==plan('P1')['student_sha256']
    assert indices[0]['resume_sha256']==source['source_sha256']
    assert all(plan(k)['student_sha256']==indices[-1]['ema_sha256'] for k in groups[1:])
    specs={}
    for k in groups:
        pl=plan(k)
        check(pl)
        specs[k]={f:v for f,v in pl.items() if f not in ('tasks','source_files','harness_files','text','devices')}
        specs[k].update(plan_path=f'plans/{k}.json',plan_sha256=sha(R/f'plans/{k}.json'),verified=info[k]['master'])
    env={g:read(R/f'raw/smoke_{g}.json') for g in range(8)}
    for g,d in env.items():assert d['physical']==g and d['gl_uuid']==d['cuda_uuid']
    profiles=hash_globs(['*.sh','*.py','training/*.sh','training/*.py','training/*.yaml','router/*.sh','router/*.py',
      'router/*.yaml','router/*.yaml.ref','training/trainwork/**/*.py','work/**/*.py','work/scripts/**/*.sh','work/outputs/libero_config/config.yaml'])
    files=hash_globs(['*.csv','audit.json','plans/*.json','raw/*.json','raw/*.sha256','logs/health.jsonl','logs/supervisor.rc','raw/events.jsonl','training/train.exit','*.md','training/*.md','router/*.md',
       'training/*.json','training/*.jsonl','training/*.csv','training/checkpoints/metrics.jsonl','training/train.log',
       'router/*.json','router/*.jsonl','training/SHA256SUMS','training/*.diff','router/shards/*.json','router/*.diff','router/*.patch','training/*.patch'])
    hhead=(HARNESS/'.git/HEAD').read_text().strip()
    if hhead.startswith('ref: '): hhead=(HARNESS/'.git'/hhead[5:]).read_text().strip()
    result=dict(project=str(P),output=str(R),created=time.time(),project_head=rev(P),full_eval_head=rev(F),
       baseline_j32_plan=sha(F/'plans/j32.json'),full_eval_verifier=sha(F/'verify.py'),
       harness=str(HARNESS),harness_commit=hhead,torch_envs={'training':'loopskip','router':'loopskip','evaluations':'easywam'},
       environment=['raw/env_loopskip.json','raw/env_easywam.json'],devices=env,
       batch=dict(world=8,per_device=16,global_batch=128,legacy_per_device=32),stage1_source=source,
       training=indices,router={'sha256':joint['joint_sha256'],'source_ema':joint['checkpoint_sha256'],'verification':'router/verified.json'},
       stages=runs,evaluations=specs,threshold=1970,suites=['libero_spatial','libero_object','libero_goal','libero_10'],
       raw_index='raw_index.csv',inputs='training/inputs.sha256.json',code_sha256=profiles,artifacts_sha256=files)
    save(R/'manifest.json',result)
    print(R/'manifest.json')
if __name__=='__main__':main()
