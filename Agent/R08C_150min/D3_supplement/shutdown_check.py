"""Read-only audit. An invocation with --seal records a single shutdown receipt."""
import re,os,json,fcntl,sys
from guard import read,digest,now,P,ROOT,R,B,smi,atomic
from runner import elapsed,D
from paths import need
from finalize_c import live_gpu_jobs
def check():
    s=read('STATUS.json')
    v=read('checks/final_validation.json')
    need(s['phase']=='closed' and s['deadline']==D and s['return_sha256']==digest('RETURN.md'),'not sealed')
    need(not read('runtime/permit.json') and not live_gpu_jobs(),'live work')
    need(v['outcome']==s['state'] and not v['active_run_group_pids'],'validation')
    need(all(digest(k)==h for k,h in v['scripts'].items()),'analysis hashes')
    need(all(digest(k)==h for k,h in read('D3_supplement/first_manifest.json').items()),'original window evidence')
    if s['state']=='COMPLETE':
        need(v['passed'] and v['all_four'] and v['verified_episodes']==8000 and v['paired_rows']>0 and v['transition_rows']>0,'incomplete data')
        need(digest('checks/transition_validation.json')==v['independent_transition_sha256'],'transition evidence')
    missing=[p for p in re.findall(r'\]\(([^)]*)\)',P('RETURN.md').read_text()) if not P(p).exists()]
    need(not missing,('links',missing))
    owners={int(pid) for pid, in smi('compute-apps','pid')}
    def events(name):
        return [x for x in map(json.loads,P('logs',name+'.jsonl').read_text().splitlines()) if x['ts']>=D['received_utc']]
    pids={k['pid'] for name in ['workers','children'] for k in events(name)}
    pids.add(s['supervisor']['pid'])
    if P('D3_supplement/transfer.json').is_file():pids.add(read('D3_supplement/transfer.json')['source'])
    need(not owners.intersection(pids),'GPU membership')
    active=[]
    for p in P('/proc').glob('[0-9]*'):
        try:
            if int(p.name)!=os.getpid() and p.stat().st_uid==os.getuid() and (p/'cwd').resolve()==ROOT and (p/'comm').read_text().strip().startswith('python') and (p/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z':
                active.append(int(p.name))
        except (OSError,ValueError):pass
    need(not active,'active Python process in experiment root')
    inventory=events('permit')
    mm=[dev['free'] for g in inventory if g.get('stage')=='evaluation' and g.get('group') for dev in g['devices'].values()]
    return dict(utc=now(),run_id=D['run_id'],elapsed_s=elapsed(),state=s['state'],recorded_pids=len(pids),active_experiment_pids=active,
        leased=False,controller_gone=True,report_sha256=digest('RETURN.md'),final_validation_sha256=digest('checks/final_validation.json'),
        report_links_checked=True,R08_stage=read(R/'logs/pipeline.json')['stage'],R08B_state=read(B/'STATUS.json')['state'],
        eval_min_sampled_free_mib=min(mm) if mm else None,source='Recorded permit snapshots, /proc, driver compute PID list and lock. No claim about exclusive tenancy.')
if __name__=='__main__':
    with open('run.lock','r+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=check()
        if sys.argv[1:]==['--seal']:
            p=P('checks/D3/shutdown.json')
            need(not p.exists(),'shutdown receipt already present')
            atomic(p,result)
        print(json.dumps(result,ensure_ascii=False))
