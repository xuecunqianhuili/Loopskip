from compare import *
import math,sqlite3,statistics
from contextlib import closing
def start(n):
    profiles={}
    for j in load(n)['entries']:
        s,t=j['suite'],j['task']
        es=json.load(open(R/f'results/{n}/{s}/task{t:02d}.json'))['episodes']
        with closing(sqlite3.connect('file:'+j['sqlite']+'?mode=ro',uri=True)) as db:
            for i,sid,eid,status in db.execute("select episode_id,sid,eid,status from episode_results where status<>'error'"):
                a=[json.loads(f)['action'] for f, in db.execute('select fields from step_rows where sid=? and eid=? and step_id<10 order by step_id',(sid,eid))]
                q=es[i]['trace'][0]
                profiles[s,t,i]=[q['obs_hash'],q['gpu'],q['inference_batch'],q['action_gears'],status,a,q['submitted_sha256']]
    return profiles
def report(c,d):
    groups=collections.defaultdict(list)
    for key,(img,gpu,bs,gears,st,a,sha) in c.items():
        img2,gpu2,bs2,gears2,st2,b,sha2=d[key]
        diff=statistics.fmean(math.dist(x[:3],y[:3]) for x,y in zip(a,b))
        groups[f'img{int(img!=img2)}_batch{int(bs!=bs2)}'].append((gpu!=gpu2,gears!=gears2,st!=st2,diff,sha!=sha2))
    return {key:dict(n=len(values),other_device=sum(x[0] for x in values),gear=sum(x[1] for x in values),flips=sum(x[2] for x in values),avg_diff=statistics.fmean(x[3] for x in values),actions_changed=sum(x[4] for x in values)) for key,values in groups.items()}
if __name__=='__main__':
    c=start('C')
    reports={n:report(c,start(n)) for n in ('F','H')}
    print(reports)
    (R/'raw/init_comparison.json').write_text(json.dumps(reports,indent=2))
