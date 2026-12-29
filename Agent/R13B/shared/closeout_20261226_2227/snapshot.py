from pathlib import Path
import sys,os,subprocess,datetime,json
H=Path(__file__).resolve().parent
B=H.parents[1]; A=B.parent/'R13A'
sys.path.insert(0,str(A/'src'))
import nvjobs
procs={}
for p in Path('/proc').glob('[0-9]*'):
 try:
  pid=int(p.name)
  if pid in {os.getpid(),os.getppid()} or p.stat().st_uid!=os.getuid():continue
  cmd=p.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
  wd=str(p.joinpath('cwd').resolve())
  if not any(str(d) in cmd or wd==str(d) or wd.startswith(str(d)+'/') for d in (B,A)):continue
  if 'bash -lc ' in cmd or 'bash -c ' in cmd:continue
  procs[pid]=dict(pgid=os.getpgid(pid),ppid=p.joinpath('stat').read_text().split(') ')[-1].split()[1],
                  cmd=cmd.split(' {')[0][:250],cwd=wd)
 except (OSError,ValueError,IndexError):pass
gpu=[]
for l in subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,memory.total','--format=csv,noheader,nounits'],text=True).splitlines():
 i,u,free,total=l.split(', ')
 pm=nvjobs.own_usage(u,None)
 own={k:v for k,v in pm.items() if k in procs}
 gpu.append(dict(id=int(i),uuid=u,free_mib=int(free),total_mib=int(total),r13=own,own_mib=sum(own.values())))
res=dict(beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),processes=procs,gpu=gpu,r13_mib=sum(g['own_mib'] for g in gpu))
with (H/(sys.argv[1]+'.json')).open('x') as f:json.dump(res,f,indent=1)
print(res['beijing'],[(g['id'],g['free_mib'],g['own_mib'],g['r13']) for g in gpu],res['r13_mib'],list(procs))
