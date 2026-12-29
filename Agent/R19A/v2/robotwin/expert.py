"""R19A v2 expert-only worker. Caller supplies an already leased single physical GPU."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
from runtime19 import p, isolated
from selection19 import scan,progress


def process(device,cell,counts,fd):
    with tempfile.TemporaryDirectory(dir=p.HERE/'tmp',prefix=f'cell-{cell:03d}-') as root:
        env=isolated(root,device)
        log=p.HERE/'logs'/f'expert-{cell:03d}-{time.time_ns()}.log'
        env.update(R19A_EXPERT_LOG=str(log),R19A_EXPERT_CHILD=str(p.HERE/'screen_pose19.py'))
        cmd=['bash','-c','set -eu; source "$OUT/src/twin_env.sh"; exec "$OUT/env/twin/bin/python" -Bu "$R19A_EXPERT_CHILD" "$1"','R19A-v2-screen',str(cell)]
        with log.open('xb') as out:
            child=subprocess.Popen(cmd,env=env,cwd=root,stdout=out,stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL,pass_fds=(fd,))
            print('START',child.pid,device['uuid'],cell,log,flush=True)
            try:
                progress(counts,active=dict(pid=child.pid,parent=os.getpid(),cell=cell,uuid=device['uuid'],
                                            log=str(log),start=time.time()))
                rc=child.wait()
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
        if rc:
            tail=log.read_text(errors='replace')[-3000:]
            print(tail,flush=True)
            if any(word in tail.lower() for word in ('drift','changed','duplicate','wrong accepted','candidate order',
                                                      'unexpected simulator','isolation','permissionerror','mismatch')):
                raise ValueError(f'expert integrity failure {log}')
            raise BlockingIOError(f'expert infrastructure rc={rc} log={log}')


def run(a,fd):
    rows,scenes,counts=scan()
    if (p.OUT/'READY.json').exists():
        p.check(len(scenes)==200,'lost accepted scenes')
        print('Dev200 already frozen')
        return
    progress(counts)
    if a.inspect:
        print(p.raw(p.HERE/'progress.json'))
        return
    p.check(a.gpu is not None and os.environ.get('R19A_LEASE'),'missing outer lease')
    device=next(d for d in p.raw(p.A/'checks/devices.json') if d['id']==a.gpu)
    p.check(device['uuid']==os.environ.get('CUDA_VISIBLE_DEVICES'),'GPU UUID mismatch')
    p.runtime_check()
    for _ in range(a.cells):
        if sum(counts)==200:
            break
        cell=next(c for c,n in enumerate(counts) if n<2)
        process(device,cell,counts,fd)
        rows,scenes,counts=scan()
        p.check(counts[cell]==2,'incomplete group')
        progress(counts)
        print('VERIFIED',sum(counts),'of 200',flush=True)
    if len(scenes)==200:
        from freeze19 import freeze
        freeze(rows,scenes,counts)


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect',action='store_true')
    parser.add_argument('--gpu',type=int,choices=range(8))
    parser.add_argument('--cells',type=int,default=1)
    a=parser.parse_args()
    if not 1<=a.cells<=100:
        parser.error('expected 1..100 cells')
    with (p.HERE/'expert.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(a,lock.fileno())
        except BlockingIOError as exc:
            print(str(exc),flush=True)
            return 75
        except Exception:
            traceback.print_exc()
            return 65
    return 0


if __name__=='__main__':
    sys.exit(main())
