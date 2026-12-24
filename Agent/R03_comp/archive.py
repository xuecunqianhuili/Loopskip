"""Post-run provenance and session, control-plane, input and output checks."""
import json,csv,subprocess,collections,hashlib
from pathlib import Path
from freeze import R,sha,check
def load(p):return json.loads(Path(p).read_text())
def main():
    name='comp' if R.name=='R03_comp' else 'r03'
    old=R.parent/'FullEval'
    current=load(R/'raw/current.json')
    assert current['exit_code']==0
    assert (R/'logs/supervisor.rc').read_text().splitlines()[-1]=='0'
    sessions=[load(f) for f in sorted((R/'raw').glob('run_*.json'))]
    plan=load(R/f'plans/{name}.json')
    check(plan)
    ctrl=R/f"logs/{current['run']}_controller.log"
    assert 'missing []' in ctrl.read_text()
    history=[json.loads(l) for l in (R/'raw/events.jsonl').read_text().splitlines()]
    events=[r for r in history if r['t']>=current['started']]
    counts=collections.Counter(e['event'] for e in events)
    progress=R/'logs/health.jsonl'
    checks=[json.loads(l) for l in progress.read_text().splitlines()] if progress.exists() else []
    sched=[r for r in checks if r['controller']==current['controller']]
    assert len(sched)==int(current['elapsed_s']//1200)
    assert all(abs(r['elapsed_s']-i*1200)<20 for i,r in enumerate(sched,1))
    workers=[load(p) for p in sorted((R/'raw').glob(current['run']+'_worker_*.json'))]
    assert all(w['rc']==0 for w in workers)
    devices=plan['devices']
    servers=[e for e in events if e['event']=='serve']
    assert len(servers)==len(workers)==len({s['gpu'] for s in servers})
    assert all(e['student']=='15bd96a62c456c2cf3507b6d8d8978d2' and e['gpu']==devices[str(e['device'])]['visible'] for e in servers)
    assert all(e['url'].startswith(('ws://127.0.0.1:','ws://localhost:')) for e in servers)
    assert len({e['url'] for e in servers})==len(servers)
    active={e['pid']:e for e in servers}
    clients=[]
    for j in plan['tasks']:
        folder=R/'recordings'/name/j['suite']/f"task{j['task']:02d}"
        for path in folder.glob('client_*.json'):
            info=load(path)
            if info['begin']<current['started']:continue
            gpu=next(k for k,d in devices.items() if d['visible']==info['gpu'])
            assert int(info['egl'])==devices[gpu]['egl']
            assert any(e['url']==info['config']['server']['url'] and e['gpu']==info['gpu'] for e in servers)
            assert info['eval_id']==j['eval_id']
            clients.append(info)
    audit=load(R/'audit.json')
    releases=[e for e in events if e['event']=='released']
    assert {e['pid'] for e in releases}==set(active)
    calls=sum(s['calls'] for s in releases)
    requests=sum(s['requests'] for s in releases)
    if len(clients)==40 and not counts['exception']:
        assert requests==audit[name]['replans'] and calls==sum(audit[name]['batch_histogram'].values())
    tasks=[r for r in csv.DictReader((R/'raw_index.csv').open()) if r['config']==name]
    assert len(tasks)==40 and sum(int(t['sql_success']) for t in tasks)==audit[name]['master']['success']
    for x in tasks:
        assert x['sql_success']==x['json_success'] and x['valid']=='50'
    with (R/'code.diff').open('w') as out:
        for file in sorted({p.relative_to(R) for p in R.glob('*.py')}|{p.relative_to(R) for p in R.glob('*.sh')}|{Path(k) for k in plan['source_files'] if k.startswith('work/')}):
            before=old/file
            after=R/file
            if before.is_file() and sha(before)==sha(after):continue
            rc=subprocess.run(['diff','-u','--label','a/'+str(file) if before.exists() else '/dev/null','--label','b/'+str(file),str(before) if before.exists() else '/dev/null',str(after)],stdout=out).returncode
            assert rc==1
    items={p.relative_to(R) for pat in ['*.py','*.sh','*.csv','*.json','*.md','*.diff','plans/*.json','raw/*.sha256','raw/*json','raw/events.jsonl','logs/*rc','logs/health.jsonl','logs/supervisor.log','logs/*worker*.log','training/features.sha256','training/*json*','training/*pt','training/*.csv','training/*.py','training/*.sh','raw/pre_reboot/*'] for p in R.glob(pat) if p.is_file() and p.name!='manifest.json'}
    manifest=dict(config=name,plan_hash=sha(R/f'plans/{name}.json'),source_hash=plan['parent_plan'],sessions=sessions,workers=workers,checks=checks,device_uuids=devices,servers=servers,worker_calls=calls,requests=requests,mean_batch=requests/calls,peak_MiB=max(s['peak'] for s in releases)/2**20,events=dict(counts),clients=len(clients),weights=plan['weights'],audit=audit,files={str(k):sha(R/k) for k in sorted(items)})
    (R/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    print({k:v for k,v in manifest.items() if k in ['worker_calls','requests','mean_batch','peak_MiB','events','clients','plan_hash']})
if __name__=='__main__':main()
