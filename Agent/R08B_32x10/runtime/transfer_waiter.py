"""One-time handover of the idle R08-B supervisor only."""
import os,signal,select
from pathlib import Path as P
from guard import read,log,ROOT,now
from paths import need
s=read('STATUS.json')
m=read('runtime/supervisor.json')
pid=m['pid']
need(P.cwd()==ROOT and pid==4068132 and m==s['supervisor'] and s['state']=='WAITING_RESOURCE','not idle')
fd=os.pidfd_open(pid)
p=P('/proc')/str(pid)
need(p.stat().st_uid==os.getuid() and (p/'cwd').resolve()==ROOT and (p/'stat').read_text().split()[21]==m['start_ticks'],'identity')
need(P('/proc/sys/kernel/random/boot_id').read_text().strip()==m['boot_id'] and m['run_id']==read('plans/identity.json')['run_id'],'boot/run')
need((p/'cmdline').read_bytes().split(b'\0')[1:]==[b'-Bu',b'src/controller.py',b'run',b''],'command')
need((p/'fd/3').samefile('run.lock') and ('WRITE '+str(pid)+' ') in (p/'fdinfo/3').read_text(),'lock')
need(not (p/'task'/str(pid)/'children').read_text().strip() and (p/'stat').read_text().split()[2]=='S' and read('STATUS.json')==s,'active')
signal.pidfd_send_signal(fd,signal.SIGTERM)
need(select.select([fd],[],[],10)[0],'original controller still running')
log('handover',dict(previous=m,previous_state=s['state'],progress=s['valid'],new_entry='resume_shared.sh',action='replaced idle R08-B controller only'))
