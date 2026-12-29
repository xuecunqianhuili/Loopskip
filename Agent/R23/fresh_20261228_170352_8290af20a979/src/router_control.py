"""R23 label shards and automatic CPU Fixed42 fit. Process-local rollback only."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

os.nice(12)
os.environ['OMP_THREAD_LIMIT']='1'
from router import RID,WORK,digest,check_path
from router_labels import (ROOT,assignments,label_path,label_signature,lock,
                           read_json,read_sealed,save,stage,validate_manifest)


def cpu():
    allowed = {'cpu'+str(i) for i in os.sched_getaffinity(0)}
    rows = [line.split() for line in Path('/proc/stat').read_text().splitlines() if line.startswith('cpu')]
    ticks = [list(map(int,row[1:9])) for row in rows if row[0] in allowed]
    return sum(map(sum,ticks)),sum(row[3] for row in ticks),len(ticks)


def available_gib():
    for l in Path('/proc/meminfo').read_text().splitlines():
        if l.startswith('MemAvailable:'):
            return int(l.split()[1])/1048576
    raise RuntimeError('No memory telemetry')


def smi(*args):
    return subprocess.check_output(['nvidia-smi',*args],text=True,timeout=25).splitlines()


def pressure():
    fields = Path('/proc/pressure/cpu').read_text().splitlines()[0].split()
    return float(fields[1].split('=')[1])


def resources(uuids):
    devices = {}
    for line in smi('--query-gpu=index,uuid,memory.free,utilization.gpu,utilization.memory,power.draw,power.limit,temperature.gpu','--format=csv,noheader,nounits'):
        i,uid,free,util,bw,pwr,limit,temp = map(str.strip,line.split(','))
        if uid in uuids:
            devices[uid] = dict(index=int(i),free_mib=int(free),gpu_util=int(util),memory_util=int(bw),
                                power=float(pwr),power_cap=float(limit),temperature=int(temp),processes={},active={})
    if set(devices)!=set(uuids):
        raise RuntimeError('inconsistent GPU UUID mapping')
    for line in smi('--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'):
        if not line.strip():
            continue
        uid,pid,used = map(str.strip,line.split(','))
        if uid in devices:
            devices[uid]['processes'][pid] = int(used)
    by_index = {str(v['index']):v for v in devices.values()}
    for line in smi('pmon','-i',','.join(by_index),'-s','u','-c','1'):
        f = line.split()
        if len(f)<5 or f[0] not in by_index or f[1]=='-':
            continue
        sm,mem = (0 if v=='-' else int(v) for v in f[3:5])
        if sm or mem:
            by_index[f[0]]['active'][f[1]] = dict(sm=sm,mem=mem)
    return devices


def spawn(args,phase,shard,gpu):
    tag = f'router_{phase}_{shard}'
    cmd = ['bash','bin/submit',str(WORK),RID,'--tag',tag,'--gpu',gpu,'--role','train','--',
           'python','src/router_train.py',phase,'--work',str(WORK),'--run-id',RID,
           '--manifest',str(args.manifest),'--seed',str(args.seed),'--stride',str(args.stride),
           '--subsets',str(args.subsets),'--epochs',str(args.epochs),'--batch',str(args.batch)]
    if phase in ('labels','budget_labels'):
        cmd.extend(['--num-shards',str(args.num_shards),'--shard-id',str(shard)])
    proc = subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True)
    raw = proc.stdout.readline()
    if not raw:
        raise RuntimeError(f'failed to submit {tag}, exit {proc.wait()}')
    identity = json.loads(raw)
    if (identity['supervisor']!=proc.pid or identity['run_id']!=RID or identity['gpu']!=gpu
            or identity['tag']!=tag):
        proc.terminate()
        raise RuntimeError('wrong submit identity')
    print('R23_LAUNCH',raw.strip(),flush=True)
    return proc,identity


def release(proc,identity,reason):
    if proc.poll() is None:
        print('R23_YIELD',json.dumps(dict(id=identity['id'],reason=reason,gpu=identity['gpu'])),flush=True)
        proc.terminate()
        proc.wait(timeout=90)


def completed(rows,phase,signature,verified):
    # Compute only the explicit trajectory paths in the signed manifest.
    count = 0
    for i,row in enumerate(rows):
        if i not in verified:
            path = label_path(phase,row)
            seal = path.with_suffix('.json')
            if not seal.exists():
                continue
            obj = read_json(seal)
            if (obj['run_id']!=RID or obj['signature']!=signature or obj['trajectory']!=row['trajectory']
                    or obj['split']!=row['split'] or obj['sha256']!=digest(path) or obj['windows']<1):
                raise RuntimeError(f'trajectory checkpoint mismatch {path}')
            verified[i] = obj['windows']
        count+=verified[i]
    return count


def run(args):
    rows = validate_manifest(args)
    phase = args.command
    allocation = read_json(WORK/'runtime/scale.json')
    if allocation['run_id']!=RID:
        raise ValueError('wrong allocation')
    single_done = WORK/'runtime/eng_single/complete.json'
    excluded = {allocation['service'],allocation['envs'][0]}
    summary = read_json(args.manifest.with_suffix('.summary.json'))
    raw_plan = read_json(args.manifest.with_suffix('.parts')/'plan.json')
    if (summary['run_id']!=RID or str(args.manifest)!=summary['manifest']
            or summary['sha256']!=digest(args.manifest) or raw_plan['run_id']!=RID
            or summary['signature']!=raw_plan['signature'] or len(rows)!=summary['trajectories']
            or summary['cells']!=100 or sum(r['transitions'] for r in rows)!=summary['transitions']):
        raise ValueError('raw data summary or signature mismatch')
    signature = label_signature(args,phase)
    base = ROOT/'control'/phase
    cfg = dict(label_signature=signature,stage=phase,train=digest(WORK/'src/router_train.py'),
               fit=digest(WORK/'src/router_fit.py'),batch=args.batch,epochs=args.epochs)
    control_sig = stage(base,cfg)
    hashes = dict(manifest=digest(args.manifest),protocol=digest(WORK/'plans/protocol.json'))
    control = dict(run_id=RID,signature=control_sig,phase=phase,manifest=str(args.manifest),
                   input_sha256=hashes,assignment=args.gpu_uuids,launch=time.time(),pid=os.getpid())
    # No prior controller may retain ownership of a shard. Wait for any
    # still-running child of this run before assigning pending trajectories.
    previous = base/'status.json'
    if previous.exists():
        old = read_json(previous)
        if old['run_id']!=RID or old['signature']!=control_sig:
            raise RuntimeError('existing scheduler state is incompatible')
        for job in old['jobs']:
            with lock(WORK/'runtime'/(job['tag']+'.lock'),blocking=True):
                pass
    assigned = assignments(args,rows,phase)
    shards = {i:set() for i in range(args.num_shards)}
    for i,s in assigned.items():
        shards[s].add(i)
    active,verified,cooldown = {},{},{}
    pressure_ticks = {uid:0 for uid in args.gpu_uuids}
    expected_costs = []
    expected_routes = []
    for r in rows:
        n = (r['transitions']+args.stride-1)//args.stride
        k = 3 if phase=='budget_labels' else 21 if r['split']=='cal' else 1+args.subsets
        expected_costs.append(8+n*(1+k))
        expected_routes.append(n*k)
    last_telemetry = time.monotonic()
    first_count = None
    first_ts = time.time()
    try:
        prior = cpu()
        time.sleep(1)
        cpu_busy = 0
        while True:
            nu = completed(rows,phase,signature,verified)
            remaining = {s for s,ids in shards.items() if ids.difference(verified)}
            for s,(proc,job) in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                del active[s]
                if code:
                    with check_path(job['log']).open('rb') as f:
                        f.seek(max(0,f.seek(0,2)-3000))
                        tail = f.read().decode(errors='replace')
                    if 'out of memory' in tail.lower():
                        cooldown[job['gpu']] = time.time()+120
                    else:
                        raise RuntimeError(f"shard {s} failed, consult {job['log']}")
            if not remaining and not active:
                break
            try:
                devices = resources(args.gpu_uuids)
                last_telemetry = time.monotonic()
            except (subprocess.TimeoutExpired,subprocess.CalledProcessError,ValueError) as exc:
                print('R23_TELEMETRY_RETRY',time.time(),repr(exc),flush=True)
                if time.monotonic()-last_telemetry>90:
                    for sh,(worker,job) in list(active.items()):
                        release(worker,job,'telemetry unavailable')
                        del active[sh]
                time.sleep(10)
                continue
            now = cpu()
            idle = (now[1]-prior[1])/max(1,now[0]-prior[0])
            prior = now
            ram = available_gib()
            psi = pressure()
            # Shared GPUs need not be idle. Distinguish actual pressure using
            # headroom, power, bandwidth and competing processes. Low CPU idle
            # limits the number of nice workers, never stalls the entire run.
            idle_cores = idle*now[2]
            cap = 1 if psi>=75 else 2 if psi>=45 or idle_cores<1 else 3 if psi>=32 or idle_cores<2 else len(args.gpu_uuids)
            # Existing workers are already counted in available headroom. Use
            # sustained pressure rather than a brief fluctuation to stop one.
            should_retire = len(active)>cap and (psi>=38 or idle_cores<.7)
            cpu_busy = cpu_busy+1 if should_retire else 0
            for s,(proc,job) in list(active.items()):
                uid = job['gpu']
                dev = devices[uid]
                competitors = {k:v for k,v in dev['active'].items() if int(k)!=job['pid']}
                why = None
                if dev['free_mib']<2048:
                    why = 'GPU headroom'
                elif dev['temperature']>=80:
                    why = 'GPU temperature'
                elif ram < 24 or cpu_busy>=5:
                    why = 'host pressure'
                    cpu_busy = 0
                external_mem = sum(v['mem'] for v in competitors.values())
                contended = (external_mem>=58 or (competitors and
                             (dev['memory_util']>=80 or dev['power']>=.88*dev['power_cap'])))
                pressure_ticks[uid] = pressure_ticks[uid]+1 if contended else 0
                if pressure_ticks[uid]>=2:
                    why = 'sustained GPU contention'
                    pressure_ticks[uid] = 0
                if why:
                    release(proc,job,why)
                    del active[s]
                    cooldown[uid] = time.time()+60
            used = {j['gpu'] for p,j in active.values()}
            if excluded and single_done.exists():
                single = read_json(single_done)
                if (single['run_id']!=RID or single['eval_id']!=RID+'_eng_single'
                        or len(single['results'])!=2):
                    raise ValueError('invalid engineering completion evidence')
                excluded.clear()
            available = [u for u in args.gpu_uuids if u not in excluded and u not in used and time.time()>=cooldown.get(u,0)
                         and devices[u]['free_mib']>=9216 and devices[u]['temperature']<75
                         and devices[u]['memory_util']<60 and devices[u]['power']<.75*devices[u]['power_cap']
                         and sum(v['mem'] for v in devices[u]['active'].values())<55]
            available.sort(key=lambda u: (sum(v['mem'] for v in devices[u]['active'].values()),
                                         devices[u]['power'], -devices[u]['free_mib']))
            capacity = min(len(available),max(0,int((ram-24)//12)),max(0,cap-len(active)))
            pending = sorted(remaining-active.keys(), key=lambda s:(-len(shards[s].difference(verified)),s))
            for uid,s in zip(available[:capacity],pending):
                active[s] = spawn(args,phase,s,uid)
            cost = sum(expected_costs[i] for i in verified)
            if first_count is None:
                first_count = cost
            rate = (cost-first_count)/max(1.,time.time()-first_ts)
            eta = round((sum(expected_costs)-cost)/rate) if rate>0 else None
            status = dict(**control,time=time.time(),jobs=[j for p,j in active.values()],
                          trajectories=len(verified),expected=len(rows),windows=nu,resources=devices,
                          cpu_idle=idle,cpu_available=now[2],cpu_psi10=psi,worker_cap=cap,reserved=sorted(excluded),ram_free_gib=ram,
                          load=os.getloadavg(),paths=sum(expected_routes[i] for i in verified),expected_paths=sum(expected_routes),
                          expected_windows=summary['replans_24'],eta_seconds=eta)
            save(previous,status)
            with (base/'events.jsonl').open('a') as f:
                f.write(json.dumps(status)+'\n')
            print('R23_SCHED',len(verified),len(rows),nu,'active',len(active),'idle',idle,flush=True)
            time.sleep(15)
        # Recompute every file hash at the barrier before admitting CPU fitting.
        if (digest(args.manifest)!=hashes['manifest'] or digest(WORK/'plans/protocol.json')!=hashes['protocol']
                or label_signature(args,phase)!=signature):
            raise RuntimeError('inputs changed under workers')
        verified.clear()
        nu = completed(rows,phase,signature,verified)
        assert len(verified)==len(rows)
        status = dict(**control,time=time.time(),jobs=[],trajectories=len(verified),
                      expected=len(rows),windows=nu,paths=sum(expected_routes))
        save(previous,status)
        save(base/'labels_done.json',status)
        if phase=='labels':
            active['fixed'] = proc,job = spawn(args,'fixed',0,'cpu')
            save(previous,dict(status,jobs=[job]))
            if proc.wait():
                raise RuntimeError('fixed training failed, see '+job['log'])
            del active['fixed']
            fixed = read_json(ROOT/'fixed/done.json')
            read_sealed(ROOT/'Fixed42.pt',fixed['signature'])
            status['fixed_updates'] = fixed['updates']
            status['fixed_sha256'] = digest(ROOT/'Fixed42.pt')
        save(previous,status)
        save(base/'done.json',status)
        print('R23_PHASE_DONE',json.dumps(status),flush=True)
    finally:
        for proc,identity in active.values():
            release(proc,identity,'controller exiting')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command',choices=('labels','budget_labels'))
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--gpu-uuids',nargs='+',required=True)
    p.add_argument('--seed',type=int,default=23021)
    p.add_argument('--stride',type=int,default=24)
    p.add_argument('--subsets',type=int,default=3)
    p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--batch',type=int,default=64)
    args = p.parse_args()
    args.num_shards = len(args.gpu_uuids)
    if (args.work.resolve()!=WORK or args.run_id!=RID or len(set(args.gpu_uuids))!=args.num_shards
            or not all(re.fullmatch('GPU-[a-f0-9-]{36}',u) for u in args.gpu_uuids)
            or not 1<=args.stride<=24 or not 1<=args.subsets<=20 or min(args.epochs,args.batch)<=0):
        p.error('wrong run, stage parameters or device list')
    check_path(args.manifest)
    def terminate(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM,terminate)
    run(args)
