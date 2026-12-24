"""Bounded second CPU service uses the already pinned 24-25 list, never reclaims lane 1."""
import os,time,json,sys,fcntl,hashlib
from pathlib import Path
from collections import defaultdict
from campaign import run,capture,C,D,B,R,LAST,read
from progress import report
def free():
    load=os.getloadavg()
    avg=float(Path('/proc/pressure/cpu').read_text().split('avg60=')[1].split()[0])
    mem=float(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/1048576
    return load[1]<38 and load[0]<41 and avg<10.0 and mem>80
def main():
    lock=(D/'lane2.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert time.time()<1797376500 and os.environ['OMP_NUM_THREADS']=='6' and os.environ['CUDA_VISIBLE_DEVICES']==''
    cfg=read(R/'harness_lock.json')
    for p,s in cfg['fingerprint'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==s
    for roster in sorted(C.glob('r2[45]t??.json')):
        name='ext'+roster.stem[1:]
        if time.time()>=1797376500 or (R/'pause_secondary').exists():break
        if (B/'ext23t08/plan.json').exists():break
        if not (B/name).exists():
            while not free() and time.time()<1797376500 and not (R/'pause_secondary').exists():
                capture('secondary_pause_resources',dict(load=os.getloadavg(),pending=name));time.sleep(300)
            if time.time()>=1797376500 or (R/'pause_secondary').exists():break
            r=report()
            if r['estimated_additional_triples'] is not None and r['estimated_additional_triples']<4:break
        capture('secondary_round',dict(name=name,load=os.getloadavg()))
        s=run(name,read(roster),cfg['wait_ms'])
        if not s or s['missing']:break
        cohort=defaultdict(dict);ab=[]
        for ep in map(json.loads,(B/name/'episodes.jsonl').read_text().splitlines()):
            key=ep['suite'],ep['task'],ep['init'];row=cohort[key]
            assert row.setdefault('sha',ep['initial_state_sha256'])==ep['initial_state_sha256']
            row[ep['policy']]=ep['success']
        for (suite,t,i),res in cohort.items():
            if res['A'] and res['G6'] and not res['Joint']:
                ab.append(dict(policy='JointFull',suite=suite,task=t,init=i))
        if ab and time.time()<LAST:run('jointfull_'+name,ab,cfg['wait_ms'])
        capture('secondary_done',dict(name=name,n=len(cohort),ablations=len(ab)))
if __name__=='__main__':main()
