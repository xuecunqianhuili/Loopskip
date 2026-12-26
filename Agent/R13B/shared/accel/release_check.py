"""Read-only contracts and process snapshot with one audit record inside R13B. No CUDA access."""
import os, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'eval'))
from protocol import *
import metrics
import run
from backend_lock import backend, ACCEL

q=read(C/'G4.json')
contract=q['identity']['contract']['source']
require(q['status']=='PASS' and all(sha(OUT.parent / key)==value for key,value in contract.items()),'G4 drift')
full=full_rows()
require(len(full)==len({(x["cell"],x["trial"]) for x in full})==L.TOTAL[B], "invalid ownership")
require(all(x['B']==1 and x['slot']==0 and x['worker']==x['cell']%16 for x in full),'slot changed')
m=protocol()
require(m['acceleration']==backend() and m['workers']==16 and run.MAX_PER_CARD==2,'acceleration contract')
require(len(set(sum(shards(),[])))==len(L.cells(B)), "lost work")
proofpath=next((ACCEL/'checks').glob('offline-'+BENCH+'-*.json'))
proof=read(proofpath)
require(proof['backend']==metrics.BACKEND_ID and proof['status']=='PASS' and proof['checkpoint']==receipt("E",False)
        and proof['compared']==156 and not proof['full_allowed'], 'CPU check')
pid=int((R/'super.pid').read_text())
cmdline=(Path('/proc')/str(pid)/'cmdline').read_bytes().decode().split('\0')[:-1]
require(cmdline[-2:]==[str(S/'super13.py'),'resume'], 'wrong trigger')
step=read(R/'progress.json')['global_step']
require(0 < step < END and not (R/'eval_F.json').exists() and not (R/'eval_E.json').exists(), 'unexpected run')
for file in HERE.glob('*.py'):
    compile(file.read_text(),str(file),'exec')
out=dict(time=stamp(),supervisor=pid,domain=BENCH,global_step=step,
         unchanged_training_files=len(contract),protocol_sha=L.digest(m),
         backend_sha=metrics.BACKEND_ID,contract=m,source_cpu_check=str(proofpath),
         logical_workers=16, services_per_device=2, scheduled_episodes=len(full),
         layout_digest=L.digest(full),trigger=cmdline,super_sha=sha(S/'super13.py'),
         state='INSTALLED_PENDING_GPU_GATE',formal_started=False)
write(ACCEL/'checks'/('release-'+BENCH+'.json'),out)
print(out['domain'],out['supervisor'],out['global_step'],out['unchanged_training_files'],
      out['scheduled_episodes'],out['state'],out['protocol_sha'])
