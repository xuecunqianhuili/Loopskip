"""Low-cost point in time observation. Covers visible, open descriptors from our own supervised group."""
import os,json,time
from pathlib import Path as P
from stat import S_ISREG
root=P.cwd()
assert root==P(__file__).resolve().parents[1]
holder=json.load(open('runtime/supervisor.json'))
pid=holder['pid']
assert (P('/proc')/str(pid)/'cwd').resolve()==root
assert (P('/proc')/str(pid)/'stat').read_text().split()[21]==holder['start_ticks']
permit=json.load(open('runtime/permit.json'))
group=permit['group']
assert time.monotonic()-permit['stamp']<8 and (P('/proc')/str(group)/'cwd').resolve()==root
seen=[];outside=[];inside=0;partial=0
for p in P('/proc').glob('[0-9]*'):
    try:
        if int(p.name)!=pid and os.getpgid(int(p.name))!=group:continue
        if p.stat().st_uid!=os.getuid():continue
        seen.append(int(p.name))
        for fd in (p/'fd').iterdir():
            try:
                if not S_ISREG(fd.stat().st_mode):continue
                flags=int((p/'fdinfo'/fd.name).read_text().split('flags:')[1].split()[0],8)
                if not (flags&os.O_ACCMODE):continue
                path=fd.resolve()
                if path.is_relative_to(root):inside+=1
                else:outside.append([int(p.name),str(path)])
            except (FileNotFoundError,PermissionError,ProcessLookupError):partial+=1
    except (FileNotFoundError,PermissionError,ProcessLookupError):pass
row=dict(time=time.time(),group=group,pids=seen,inside_regular_write_fds=inside,outside=outside,unreadable_or_closed=partial)
with open('review/write_observations.jsonl','a') as f:f.write(json.dumps(row)+'\n')
print(row)
