"""Read-only snapshot of earlier experiments. Do not import torch, MuJoCo or project code."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import os
import re

from archive import (ROOT,FIVE,REF,EMA,ROUTER,RESUME,DATA,
                     Archive,read_json,filehash,rel)

ORIG=ROOT/'outputs/wam_runs'
WEIGHTS=ROOT/'outputs/wam_libero'
H8=WEIGHTS/'h8_e8_stage1_skip7/final.pt'
J8=WEIGHTS/'h8_e8_stage2_routers/joint.pt'
TEACHER=REF.parent.parent/'LoopedWAM/policy.pt'
EXP=FIVE.parent
ONE=EXP/'01-layer-skip'
TWO=EXP/'02-gear-comparison'
THREE=EXP/'03-layer-skip'
FOUR=EXP/'04-throughput'
R01,R02,R03=[ROOT/'Agent'/name for name in ('R01','R02','R03')]
BJT=timezone(timedelta(hours=8))


def stamp():
    return datetime.now(BJT).isoformat(timespec='seconds')


def watch():
    held=Path('/proc/locks').read_text().splitlines()
    pids=[]
    paths=[]
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            cwd=(proc/'cwd').resolve(strict=True)
            if proc.stat().st_uid!=os.getuid() or not cwd.is_relative_to(ROOT) or cwd.is_relative_to(ROOT/'Agent/FullEval'):
                continue
            argv=(proc/'cmdline').read_bytes().decode(errors='replace').strip('\0').split('\0')
            if any(a.startswith(('loopskip.wam.','multiprocessing.spawn')) or
                   a.endswith(('iteration.py','finish_full.py','worker.py','rollout.py','schedule.sh',
                               'campaign.py','r03_bench.py','r02_bench.py','iterate.sh','eval_libero.py'))
                   for a in argv) or cwd.is_relative_to(EXP) or cwd.is_relative_to(ROOT/'Agent'):
                pids.append(dict(pid=int(proc.name),cwd=rel(cwd),args=argv[:7]))
        except (FileNotFoundError,PermissionError,OSError):
            continue
    for path in [*(ORIG/f'{name}.stage' for name in ('train','rollout','full')),
                 FOUR/'stop',FIVE/'runs/controller.lock',FIVE/'runs/full.queue.paused',
                 ORIG/'gear_review/matched.lock',*sorted((FIVE/'runs').glob('*.exit')),
                 *sorted((THREE/'runs/harness').glob('*/resume.lock')),
                 *sorted(R02.glob('raw/*lock'))]:
        if path.is_file():
            s=path.stat()
            dev=(os.major(s.st_dev),os.minor(s.st_dev),s.st_ino)
            locks=[]
            for line in held:
                m=re.search(r'\b([0-9a-fA-F]+):([0-9a-fA-F]+):(\d+)\b',line)
                if m and (int(m[1],16),int(m[2],16),int(m[3]))==dev:
                    locks.append(line)
            paths.append(dict(path=rel(path),value=path.read_text()[:150].strip(),locks=locks))
    return dict(time=stamp(),processes=pids,markers=paths)


def assets(verified=None):
    root32=WEIGHTS/'stage1_skip7'
    h=read_json(J8.parent/'labels_manifest.json')
    assert h['checkpoint']==str(H8)
    selected={EMA,ROUTER,RESUME,H8,REF,TEACHER,DATA/'dataset_stats.json',REF.parent/'dataset_stats.json',
              *J8.parent.glob('*.pt'),H8.parent/'epoch_05.pt'}
    candidates=set()
    for place in (WEIGHTS,ORIG,EXP):
        for p in place.rglob('*.pt'):
            if p.name in ('state.pt','skip.pt','loop.pt','joint.pt') or p.stat().st_size>1300000000:
                candidates.add(p)
    rows=[]
    hashes={}
    for p in sorted(candidates|selected):
        item=dict(path=rel(p),bytes=p.stat().st_size,sha256='',category='',identity='',horizon='',prefix='',step='',
                  train_checkpoint='',router_epoch='',epsilon_training='',video_gate='',gears='')
        if p in selected:
            item['sha256']=hashes[rel(p)]=filehash(p) if verified is None else verified[rel(p)]
        if p.suffix=='.json':
            item.update(category='stats')
        else:
            with Archive(p) as z:
                d=z.meta
                config=d.get('loopskip_config',d.get('config',d))
                item.update(identity=d.get('identity',d.get('backbone_identity','')),
                            horizon=config.get('action_horizon',''),prefix=config.get('end_prefix',config.get('exec_prefix','')),
                            step=d.get('step',d.get('update','')))
                if 'router_type' in d:
                    item.update(category=d['spec']['family'],router_epoch=d['metrics']['epoch'],
                                epsilon_training=config.get('calibrated_epsilon'),video_gate=bool(d['video_gate_spec']),
                                gears=z.arr(d['state_dict']['gears']).tolist(),train_checkpoint=config['checkpoint'])
                    if p.parent==J8.parent:
                        assert (item['horizon'],item['prefix'],item['identity'])==(8,8,h['backbone_identity'])
                        assert ROOT/config['checkpoint']==H8
                    if p==ROUTER:
                        assert (item['horizon'],item['prefix'])==(32,10) and Path(config['checkpoint'])==EMA
                elif p in (REF,TEACHER):
                    item.update(category='official',horizon=32,prefix=10)
                elif 'optimizer' in d:
                    item.update(category='resume')
                else:
                    item.update(category='student')
                    if p in (H8,EMA):
                        assert d['ema_trainable'] and all(x in d['ema_trainable'] for x in ('student_action','gear_condition','coda_gear_condition'))
        rows.append(item)
    by={r['path']:r for r in rows}
    assert by[rel(H8)]['step']==21700 and by[rel(H8)]['identity']==by[rel(J8)]['identity']
    assert by[rel(EMA)]['step']==4340 and by[rel(EMA)]['identity']==by[rel(ROUTER)]['identity']
    assert by[rel(EMA)]['identity']==read_json(ROUTER.parent/'labels_manifest.json')['backbone_identity']
    assert read_json(DATA/'dataset_stats.json')==read_json(REF.parent/'dataset_stats.json')
    base32=[r for r in rows if r['horizon']==32 and r['category'] in ('student','resume')]
    raw=read_json(FIVE/'status.json')
    assert all(k in raw for k in ['stage','training'])
    old_plans=[]
    for p in sorted((ORIG/'plans').glob('eval.*.jsonl')):
        for line in p.read_text().splitlines():
            import json
            args=json.loads(line)
            old_plans.append(dict(plan=rel(p),tag=args[args.index('--tag')+1],args=args))
    held05=any(p['locks'] for p in watch()['markers'] if p['path']==rel(FIVE/'runs/controller.lock'))
    old_routes=read_json(ONE/'runs/frozen.json')['sha256']
    artifacts={p:filehash(ONE/p)==old_routes[p] for p in ('runs/frozen/route18.npz','runs/frozen/route24.npz')}
    evidence=[ONE/'runs/frozen.json',ONE/'runs/frozen/route18.npz',ONE/'runs/frozen/route24.npz',
              THREE/'runs/serial.json',TWO/'reports/all_attempts.csv',TWO/'reports/episodes.csv',
              FIVE/'source/iteration.py',R01/'freeze.json',R02/'work/r02_infer.py',R02/'raw/bench/main00/plan.json',
              ROOT/'scripts/wam_libero/04_eval_all_libero.sh',ROOT/'scripts/wam_libero/06_horizon_study.sh',
              ROOT/'loopskip/wam/experiment_audit.py',ROOT/'results/libero/paired_stats_and_plots/master_table.csv',
              *sorted((ORIG/'plans').glob('eval.*.jsonl'))]
    files={rel(p):filehash(p) for p in evidence}
    r03=[rel(p) for p in R03.rglob('*') if p.is_file() and (p.suffix in ('.pt','.npz','.sqlite','.safetensors') or p.name in ('freeze.json','frozen.json'))]
    summary=dict(original_eval_plans=old_plans, highest_saved_32_10=max(r['step'] for r in base32),
                 original_h32_final=(root32/'final.pt').exists(),original_h32_joint=(WEIGHTS/'stage2_routers/joint.pt').exists(),
                 latest_same_inode_resume4340=RESUME.samefile(root32/'latest.pt'),preexisting_05=raw,
                 controller_lock_held=held05,old_route_hashes_ok=artifacts,r03_files=r03,source_sha256=files)
    return rows,summary


if __name__=='__main__':
    import json
    print(json.dumps(watch(),indent=2))
    print(json.dumps(assets()[1],indent=2))
