from host24 import *
import signal
j=read('state/controller.json')
pid=j['pid']
check(alive(j) and j['signature']==ident() and Path('/proc',str(pid),'cwd').resolve()==D,'controller identity')
check(Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0')[1:3]==[b'-B',b'src/control24.py'],'controller command')
if '--initial' in sys.argv:
    check(subprocess.check_output(["tmux","-S",str(D/"run/tmux.sock"),"display-message","-t","control24","-p","#{pane_pid}"],text=True).strip()==str(pid),"tmux ownership")
    check(alive(j) and pid==2373406 and Path('/proc',str(pid),'wchan').read_text().strip() in ('do_select','hrtimer_nanosleep','do_sys_poll','poll_schedule_timeout.constprop.0'),'not original sleeping R24 controller')
    subprocess.run(["tmux","-S",str(D/"run/tmux.sock"),"send-keys","-t","control24","C-c"],check=True)
    log('logs/recovery.jsonl',event='load progress reporter, verified old controller only',pid=pid)
else:Path('state/reload-'+str(pid)).touch()
for _ in range(80):
    if not alive(j):break
    time.sleep(.25)
check(not alive(j),'handoff timeout')
time.sleep(.6)
subprocess.run(['./launch.sh','resume'],check=True)
