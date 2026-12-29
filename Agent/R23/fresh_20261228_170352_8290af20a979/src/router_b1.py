"""Interleaved, process-local B1 latency on real fixed R23 observations.

All inputs and weights are read before timing. CUDA synchronization immediately
precedes RGB preprocessing and follows the official CPU action packet. Disk I/O,
metadata hashes, transport, environment work and one-time T5 encoding are excluded.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time
import threading
from unittest.mock import patch

import numpy as np
import torch

import policy_r23
from policy_validate import verify_input
from router import WORK,RID,check_path,digest,load_router
from router_labels import ROOT,read_json,save

KINDS = ('Fixed42','Adaptive')


def command(*args):
    return subprocess.check_output(['nvidia-smi',*args],text=True,timeout=10).strip()


def snapshot(uid):
    fields = ('index','uuid','memory.free','utilization.gpu','temperature.gpu','clocks.sm','power.draw')
    gpu = command('-i',uid,'--query-gpu='+','.join(fields),'--format=csv,noheader,nounits')
    state = dict(zip(fields,[v.strip() for v in gpu.split(',')],strict=True))
    if state['uuid']!=uid:
        raise RuntimeError('UUID mismatch')
    query = command('-i',uid,'--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits')
    processes = {}
    for line in query.splitlines():
        pid,used = map(str.strip,line.split(','))
        if int(pid)!=os.getpid():
            processes[pid] = int(used)
    return dict(ns=time.time_ns(),gpu=state,others=processes,loadavg=os.getloadavg())


def pmon(index):
    # Process columns are used only for contemporaneous resource contention.
    return subprocess.Popen(['stdbuf','-oL','nvidia-smi','pmon','-i',str(index),'-d','1','-s','um'],
                            text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)


def parse_pmon(stdout):
    rows = []
    tick = -1
    for s in stdout.splitlines():
        v = s.split()
        if s.lstrip().startswith('#'):
            if 'pid' in v:
                tick += 1
            continue
        if not v:
            continue
        if len(v)<5 or not v[0].isdigit():
            raise ValueError('pmon unsupported')
        if v[1]=='-':
            continue
        rows.append(dict(tick=tick,gpu=int(v[0]),pid=int(v[1]),type=v[2],
                         sm=None if v[3]=='-' else int(v[3]),mem=None if v[4]=='-' else int(v[4])))
    return rows


class PacketClock:
    def __init__(self,base):
        self.base = base
        self.prepare = policy_r23._inputs
        self.t0 = self.t1 = None

    def __getattr__(self,key):
        return getattr(self.base,key)

    def begin(self,*args):
        torch.cuda.synchronize()
        self.t0 = time.perf_counter_ns()
        return self.prepare(*args)

    def __call__(self,*args):
        out = self.base(*args)
        torch.cuda.synchronize()
        self.t1 = time.perf_counter_ns()
        return out


def _collect(args,doc):
    uid = args.gpu_uuid
    samples = doc['gpu_snapshots']
    for j in range(3):
        if j:
            time.sleep(1)
        samples.append(snapshot(uid))
    # Idle memory reservations are allowed. Leave room for observed policy peak,
    # context overhead, transient tensors, and the other processes' allocations.
    if min(int(s['gpu']['memory.free']) for s in samples)<8192:
        return 'less than 8 GiB free'
    if any(int(s['gpu']['utilization.gpu'])>0 for s in samples):
        return 'GPU activity during idle probe'
    if not all(s['others']==samples[0]['others'] for s in samples):
        return 'external GPU reservations changed during idle probe'
    # Device-wide SM utilization may report zero when per-process telemetry
    # shows work. Reject that condition before loading a 4 GiB model.
    try:
        preflight = parse_pmon(command('pmon','-i',samples[0]['gpu']['index'],'-s','u','-c','2'))
    except ValueError:
        return 'unreadable per-process preflight telemetry'
    doc['preflight_pmon'] = preflight
    if any(r['pid']!=os.getpid() and ((r['sm'] or 0)>0 or (r['mem'] or 0)>0) for r in preflight):
        return 'external GPU compute or bandwidth observed in per-process preflight'
    folder = ROOT/'frozen'
    verified = read_json(folder/'verified.json')
    if verified['run_id']!=RID:
        raise ValueError('weights not verified for this run')
    controllers = {}
    for k in KINDS:
        f = folder/(k+'.pt')
        if digest(f)!=verified['probes'][k]['weights']:
            raise ValueError('unverified weights')
        controllers[k] = load_router(f)
    doc['freeze_signature'] = verified['signature']
    inputs = []
    for path in args.plans:
        check_path(path)
        obs,meta = verify_input(path)
        inputs.append(obs)
        doc['sources'].append(dict(path=str(path),sha256=meta['sha256'],instruction=meta['instruction']))
    model = policy_r23.Policy(action_loops=4,steps=2)
    if model.info['gpu_uuid']!=uid:
        raise RuntimeError('unexpected actual GPU')
    doc['model'] = model.info
    expected = {}
    for rep in range(args.warmup):
        for i,obs in enumerate(inputs):
            for k in KINDS:
                model.router = controllers[k]
                _,meta = model.predict(obs,obs['instruction'])
                expected[(i,k)] = meta['sha256']['actions'],meta['route'],meta['calls']
    torch.cuda.synchronize()
    samples.append(snapshot(uid))
    if samples[-1]['others']!=samples[0]['others']:
        return 'external GPU reservations changed during warmup'
    monitor = pmon(samples[0]['gpu']['index'])
    raw = []
    busy = threading.Event()
    def drain():
        for line in monitor.stdout:
            raw.append(line)
            if line.strip() and not line.strip().startswith('#'):
                try:
                    for r in parse_pmon(line):
                        if r['pid']!=os.getpid() and ((r['sm'] or 0)>0 or (r['mem'] or 0)>0):
                            busy.set()
                except ValueError:
                    busy.set()
    reader = threading.Thread(target=drain,daemon=True)
    reader.start()
    try:
        time.sleep(1.1)
        if monitor.poll() is not None:
            return 'per-process utilization monitor unavailable'
        clock = PacketClock(model.base)
        with patch.object(model,'base',clock), patch.object(policy_r23,'_inputs',clock.begin):
            for rep in range(args.repeats):
                for i,obs in enumerate(inputs):
                    for slot,k in enumerate(KINDS if (i+rep)%2==0 else KINDS[::-1]):
                        if busy.is_set():
                            return 'external GPU utilization or unavailable telemetry'
                        model.router = controllers[k]
                        clock.t0 = clock.t1 = None
                        ns = time.time_ns()
                        _,meta = model.predict(obs,obs['instruction'])
                        measured = meta['sha256']['actions'],meta['route'],meta['calls']
                        if measured!=expected[(i,k)]:
                            raise RuntimeError('interleaved packet or route differed from warmup')
                        doc['measurements'].append(dict(rep=rep,input=i,slot=slot,policy=k,start_ns=ns,
                                  latency_ms=(clock.t1-clock.t0)/1e6,route=meta['route'],calls=meta['calls'],
                                  action_sha256=measured[0],peak_bytes=meta['peak_bytes']))
                samples.append(snapshot(uid))
                if samples[-1]['others']!=samples[0]['others']:
                    return 'external GPU reservations changed'
                if int(samples[-1]['gpu']['memory.free'])<2048:
                    return 'insufficient remaining headroom'
        time.sleep(1.1)
    finally:
        monitor.terminate()
        monitor.wait(timeout=8)
        reader.join(timeout=2)
        err = monitor.stderr.read()
        try:
            doc['pmon'] = parse_pmon(''.join(raw))
        except ValueError:
            doc['pmon'] = []
        doc['monitor_error'] = err.strip()
    if not any(r['pid']==os.getpid() and (r['sm'] or 0)>0 for r in doc['pmon']):
        return 'no attributable SM utilization sample'
    if any(r['pid']!=os.getpid() and ((r['sm'] or 0)>0 or (r['mem'] or 0)>0) for r in doc['pmon']):
        return 'another process used GPU compute or memory bandwidth'
    if monitor.returncode not in (-15,0) or err.strip():
        return 'unreliable utilization telemetry'
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-id',required=True)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--gpu-uuid',required=True)
    p.add_argument('--plans',required=True,type=Path,nargs='+')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--warmup',default=2,type=int)
    p.add_argument('--repeats',default=10,type=int)
    args = p.parse_args()
    if (args.run_id!=RID or args.work.resolve()!=WORK or not re.fullmatch('GPU-[0-9a-f-]{36}',args.gpu_uuid)
            or os.environ.get('CUDA_VISIBLE_DEVICES')!=args.gpu_uuid or args.warmup<1
            or args.repeats<2 or args.repeats%2 or args.output.suffix!='.json'):
        p.error('wrong run, device, warmup or even repeat count')
    if check_path(args.output).exists():
        p.error('select a unique B1 output so failed attempts are preserved')
    doc = dict(run_id=RID,pid=os.getpid(),gpu_uuid=args.gpu_uuid,clock='perf_counter_ns',sync='CUDA both ends',
               scope='native RGB to CPU qpos, T5 memo warm, includes routing, B1, excludes post-inference trace and I/O',
               warmup=args.warmup,repeats=args.repeats,measurements=[],sources=[],gpu_snapshots=[],
               status='B1_PENDING',script_sha256=digest(Path(__file__).resolve()))
    try:
        reason = _collect(args,doc)
    except (subprocess.SubprocessError,OSError) as ex:
        reason = 'telemetry error: '+str(ex)
    if reason:
        doc['reason'] = reason
    else:
        doc['status'] = 'OK'
        doc['latency_ms'] = {}
        for k in KINDS:
            a = np.array([m['latency_ms'] for m in doc['measurements'] if m['policy']==k])
            doc['latency_ms'][k] = dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),
                                         p95=float(np.percentile(a,95)),std=float(a.std()))
    save(args.output,doc)
    print('R23_B1',doc['status'],doc.get('reason',doc.get('latency_ms')))


if __name__=='__main__':
    main()
