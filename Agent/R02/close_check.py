"""Fold up the finished controller. Never start, signal or modify a worker."""
import json, os, subprocess, time, datetime, zoneinfo, csv
from pathlib import Path
R=Path(__file__).resolve().parent
now=int(time.time())
status=json.loads((R/'status.json').read_text())
assert status['phase']=='closed' and status['export_code']==0
stamp=datetime.datetime.fromtimestamp(now,zoneinfo.ZoneInfo('Asia/Shanghai')).isoformat()
assert not any(j['status']=='running' for j in status['jobs'].values())
session=status['session']
exists=subprocess.run(['tmux','has-session','-t','='+session],capture_output=True).returncode==0
active={}
for proc in Path('/proc').glob('[0-9]*'):
    try:
        if int(proc.name)==os.getpid() or proc.stat().st_uid!=os.getuid():continue
        command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='ignore')
        if not command or not command.split()[0].rsplit('/',1)[-1].startswith(('python','vla-')):continue
        if R in [proc.joinpath('cwd').resolve(),*proc.joinpath('cwd').resolve().parents] or str(R) in command:
            active[proc.name]=command[:240]
    except (FileNotFoundError,PermissionError,ProcessLookupError):pass
with (R/'harness_benchmark.csv').open() as f: queues=list(csv.DictReader(f))
n=lambda k:sum(int(x[k]) for x in queues)
with (R/'runs.csv').open() as f:episodes=[r for r in csv.DictReader(f) if r['kind']=='development']
with (R/'raw/close_checks.jsonl').open('a') as log:
    rec=dict(time=stamp,load=os.getloadavg(),cpu_pressure=Path('/proc/pressure/cpu').read_text().splitlines()[0],
             session_present=exists,active_python=active,controller=status['phase'],queues=len(queues),
             submitted=n('valid'),remaining=n('missing'),errors=n('errors'),retries=n('retries'),
             development=len(episodes),pending_compute_s=0,dispatch_remaining_s=max(0,status['stop_dispatch']-now),
             to_review_s=max(0,status['stop']-now),to_deadline_s=status['deadline']-now)
    print(json.dumps(rec));print(json.dumps(rec),file=log)
assert not exists and not active
assert len(queues)==15 and n('valid')==n('planned')==112 and len(episodes)==108
assert n('missing')==n('errors')==n('retries')==0
