"""Transfer our idle R08-C D3 monitor, preserving its hard deadline and exclusive lock."""
import fcntl,os,select,signal,time,sys
from guard import read,atomic,P,ROOT,now,digest
from runner import elapsed,D
from paths import need
from eval_resources import pipeline
from finalize_c import live_gpu_jobs
def main():
    folder=P('D3_supplement')
    need(P.cwd()==ROOT and D==read(folder/'run.lock') and D['boot_id']==P('/proc/sys/kernel/random/boot_id').read_text().strip() and elapsed()<8400,'phase or deadline')
    pipeline()
    need(not (folder/'transfer.json').exists(),'already transferred')
    for path,h in read(folder/'evaluation_guard.json').items():need(digest(path)==h,path)
    s=read('STATUS.json')
    sup=read('runtime/supervisor.json')
    pid=sup['pid']
    need(s['state']=='WAITING_RESOURCE' and s['supervisor']==sup and sup['run_id']==D['run_id'] and sup['boot']==D['boot_id'],'identity or state')
    fd=os.pidfd_open(pid)
    p=P('/proc')/str(pid)
    need((p/'cwd').resolve()==ROOT and (p/'stat').read_text().split()[21]==sup['start_ticks'] and
         b'D3_supplement/supervise.py' in (p/'cmdline').read_bytes().split(b'\0'),'controller identity')
    need(not read('runtime/permit.json') and not live_gpu_jobs() and not (p/'task'/str(pid)/'children').read_text().strip(),'active jobs')
    pipeline()
    atomic(folder/'transfer.json',dict(utc=now(),source=pid,run_id=D['run_id'],elapsed_s=elapsed(),parent=sup,commits=s['by_config'],reason='R08 evaluation confirmed. Preserve priority and verify actual allocation before resuming D3.'))
    signal.pidfd_send_signal(fd,signal.SIGTERM)
    need(bool(select.select([fd],[],[],35)[0]),'previous controller active')
    need(read('STATUS.json')['phase']=='handoff' and not read('runtime/permit.json') and not live_gpu_jobs(),'handoff not clean')
    os.execv(str(folder/'evaluation_commands.sh'),[str(folder/'evaluation_commands.sh'),'resume'])
if __name__=='__main__':main()
