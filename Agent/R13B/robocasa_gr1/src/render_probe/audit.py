"""Check the existing pair and the non-scoring GPU1 reproducer without clearing any state."""
import ast,collections
from gr1_pair import *
base=D/'logs/scene_audit'
names={L.logid(row['cell'],row['trial'])+'.json':row for row in p.full_rows()}
f,e=(p.root('full',SIDS[k]) for k in ('F','E'))
x=L.load(f/'absolute.json')
require(x=={k:v for k,v in read(f/'report.json').items() if k!='excluded'},'sealed report')
result={'sids':SIDS,'model_counts':{},'diagnostic':{},'status':'UNSTABLE'}
for k,sid in SIDS.items():
    p.validate(sid,False)
    scan(k,names)
    folders=p.root('full',sid)/'C'
    counts=collections.Counter()
    data={}
    for name in seen[k]:
        row=L.load(folders/name)
        counts.update(dict(episodes=1,requests=row['queries'],graph_replays=row['acceleration']['graph_replays']))
        t=row['trial']
        key=L.digest(dict(scene=L.digest(L.load(p.plan(sid)/'full'/name)),trial={j:t[j] for j in m.PAIR_FIELDS}))
        assert key not in data
        data[key]=dict(task=t['task'],mode=t['condition'],success=row['success'],seconds=row['episode_s'],planning=row['planning_s'],plans=row['queries'],steps=row['steps'],sha256=L.digest(row))
    if k=='F':
        require(p.sig(data)==x['records_digest'] and len(data)==1200,'report mismatch')
        counts['successes']=sum(r['success'] for r in data.values())
        require(counts['successes']==x['per_condition']['tabletop']['successes'],'success mismatch')
    result['model_counts'][k]=dict(counts,records_digest=p.sig(data))
diff,=list((e/'differences').glob('*.json'))
a,b=(read(diff)[j] for j in ('expected','observed'))
require(a==L.load(p.plan(SIDS['F'])/'full/003-001.json'),'wrong expected')
require(all(a[j]==b[j] for j in a if j not in ('frame_evidence','fields','initial_obs')),'unexpected state')
require([j for j in a['fields'] if a['fields'][j]!=b['fields'][j]]==['video.ego_view'],'unexpected fields')
require(not (e/'C/003-001.json').exists(),'result should not exist')
text=(base/'reset_gpu1.log').read_text().splitlines()
cnt=ast.literal_eval(next(x.split('frozen ')[1] for x in text if x.startswith('frequencies frozen ')))
rgb={x.split()[3]:x.split()[4] for x in text if x.startswith('sample frozen ')}
hist=collections.Counter()
for h,n in cnt.items():hist[rgb[h]]+=n
expected,observed=(j['frame_evidence']['latest_rgb']['sha256'] for j in (a,b))
require(hist[expected]>0 and hist[observed]>0 and expected!=observed,'reproduction')
result['diagnostic']=dict(scored=False,scene='003-001',initial_id=a['initial_id'],raw_unique=len(cnt),policy_unique=len(hist),n_including_initial=sum(cnt.values()),policy_rgb_hist=hist,expected=expected,observed=observed,source_sha256={str(path.relative_to(D)):sha(path) for path in [diff,base/'reset_gpu1.log',base/'locate_gpu1.log',p.root('cold',SIDS['E'])/'drift.json',f/'absolute.json']})
result['paired_prefix']=len(seen['E'])
L.seal(D/'checks/scene_audit/003-001.json',result)
print(result['model_counts'],result['paired_prefix'],len(cnt),len(hist))
