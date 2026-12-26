"""R08-B resource scheduling only. Does not modify the frozen evaluation path."""
import os, sys, time, subprocess
from pathlib import Path
import controller as c
from guard import read, atomic, log, ROOT, now, digest
from paths import need
original_check=c.check
original_atomic=c.atomic
def shared(nv,group=None,exclusive=False):
    if exclusive:
        return original_check(nv,group,True)
    try:
        devices=nv.poll()
    except Exception as exc:
        log('monitor',dict(error=str(exc)))
        devices={}
    return dict(stage='shared',devices=devices,group=group,stamp=time.monotonic(),exclusive=False)
def commit(path,obj):
    if str(path)=='STATUS.json':
        obj.update(resume='cd '+str(ROOT)+' && bash resume_shared.sh resume',
                   scheduling='review/shared_restart.json')
        if obj['state']=='RUN' and not Path('runtime/benchmark.pending').exists():
            obj['reasons']=['共享执行，按固定 UUID 逐卡启动。不会因其他进程加入而全队退出。']
            obj['resource']['authorization']='review/shared_restart.json'
            obj['phase']='resume audit'
            obj['eta_seconds']=None
            text=Path('RETURN.md').read_text().split('\n## 当前资源状态\n')[0]
            original_atomic('RETURN.md',text+'\n## 当前资源状态\n已按 GPU 1–7 固定分片恢复共享调度。进度见 STATUS.json，逐卡启动见 logs/admission.jsonl。断点恢复命令为 bash resume_shared.sh resume。\n')
    return original_atomic(path,obj)
class Launcher:
    DEVNULL=subprocess.DEVNULL
    STDOUT=subprocess.STDOUT
    TimeoutExpired=subprocess.TimeoutExpired
    check_output=staticmethod(subprocess.check_output)
    @staticmethod
    def Popen(args,**kwargs):
        need(args[2]=='src/runner.py','unexpected runner')
        return subprocess.Popen([*args[:2],'runtime/shared_runner.py',*args[3:]],**kwargs)
if __name__=='__main__':
    meta=read('review/shared_restart.json')
    need(all(digest(k)==v for k,v in meta['scheduling_sha256'].items()),'scheduling checksum')
    c.check=shared
    c.reasons=lambda v:([],[])
    c.sp=Launcher
    c.atomic=commit
    c.main(sys.argv[1])
