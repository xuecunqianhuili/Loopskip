"""Read-only integrity census over every entry in one explicitly named R23 recording."""
import json,sqlite3,os,time,sys,hashlib
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parents[1]/'bin'))
from master import W,R,read,sha,save,now
assert len(sys.argv)==4 and sys.argv[1:3]==[str(W),R] and W==P.cwd()
label=sys.argv[3];assert label in ('dev_Fixed42','dev_Adaptive')
ev=R+'_'+label
spec=read('runtime/'+label+'/spec.json')
assert spec['eval_id']==ev and spec['run_id']==R
for f,h in spec['signature'].items():assert sha(f)==h
root=W/'records'/ev
db=root/f'recording-{ev}.sqlite'
conn=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)
conn.execute('begin')
items=dict(conn.execute('select eid,case when status="error" then "error" else "committed" end from episode_results'))
records=[]
assert conn.execute("pragma quick_check").fetchone()[0]=='ok'
for folder in (root/'episodes').iterdir():
 if not (folder/'episode.json').is_file():continue
 ep=read(folder/'episode.json')
 assert ep['run_id']==R and ep['eval_id']==ev and ep['eid']==folder.name
 def rows(n):return [json.loads(line) for line in (folder/n).open()] if (folder/n).is_file() else []
 state=items.get(folder.name,'uncommitted')
 evs=rows('sim_events.jsonl')
 reached=any(e['event']=='native_terminal' for e in evs) or (folder/'result.json').exists()
 controls=rows('controls.jsonl')
 assert reached==(state=='committed'),folder
 assert (not controls or not controls[-1]['done'] or reached),folder
 records.append(dict(key=ep['key'],eid=ep['eid'],state=state,terminal=reached,control_count=len(controls),stage=evs[-1]['event'] if evs else None,folder=str(folder)))
assert set(items).issubset(r['eid'] for r in records)
evidence=dict(run_id=R,eval_id=ev,ts=now(),database_sha256=sha(db),script=sha(__file__),episodes=records)
save(W/'runtime'/label/f'census_{time.time_ns()}.json',evidence)
print(ev,len(records),sum(r['terminal'] for r in records),'orphan terminals 0')
for r in records:
 if not r['terminal']:print(r['key'],r['state'],r['stage'],r['control_count'])
