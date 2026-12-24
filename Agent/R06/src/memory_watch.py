"""Read-only UUID snapshots during low-memory co-tenancy. No CUDA contexts."""
import os,time,json,subprocess
from common import *
from devices import now,MAP
def poll():
    last=set(range(8))
    while True:
        if read(LOG/'state.json')['stage'] in ('COMPLETE','BLOCKED'):break
        try:
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True,timeout=12)
            byid={u:int(n) for u,n in [s.split(', ') for s in raw.strip().splitlines()]}
            free={k:byid[m['visible']] for k,m in MAP.items()}
            low={i for i,x in free.items() if x<4096}
            sample=dict(utc=now(),free=free,alerts=sorted(low),apps={})
            for i in low:
                sample['apps'][i]=subprocess.check_output(['nvidia-smi','-i',MAP[i]['visible'],'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=8).strip().splitlines()
            if low!=last: print(sample,flush=True)
            with (LOG/'free_memory.jsonl').open('a') as f: print(json.dumps(sample),file=f)
            last=low
        except Exception as e: print(now(),e,flush=True)
        time.sleep(10 if last else 60)
if __name__=='__main__':poll()
