from compare import *
def persistence(n):
 counts=collections.defaultdict(collections.Counter)
 depth=[4,6,9,12,18,24,30]
 for j in load(n)['entries']:
    s,t=j['suite'],j['task']
    for ep in json.load(open(R/f'results/{n}/{s}/task{t:02d}.json'))['episodes']:
        tr=ep['trace']
        for x,y in zip(tr,tr[1:]):
            g=y['action_gears']
            last=x.get('proposed',x['action_gears'])[-1]
            hint=min(last,3 if y['video_depth']==12 else 6)
            selected=max(g[0],hint)
            for tag in ('all',str(int(ep['success'])),s):
                q=counts[tag]
                q.update(plans=1,oldlast_exact=int(last==g[-1]),first_exact=int(g[0]==g[-1]),close=int(abs(g[-1]-last)<=1),
                         cap=int(last>hint),lift=int(selected>hint),calls=len(g),oldcost=sum(depth[k] for k in g),
                         projected=sum(depth[selected] for _ in g),different=sum(int(k!=selected) for k in g),
                         below_last=int(selected<g[-1]),at_peak=int(selected>=max(g)))
                q[str(selected)]+=1
                q['final'+str(g[-1])]+=1
                q['prev'+str(last)]+=1
 for q in counts.values():
    q['independent']=sum(q['final'+str(i)]*q['prev'+str(i)] for i in range(7))/q['plans']**2
    q['exact']=q['oldlast_exact']/q['plans']
 print(n,dict(counts['all']),[(k,round(x['exact'],3),round(x['independent'],3)) for k,x in counts.items()])
 (R/f'raw/persist_{n}.json').write_text(json.dumps(counts,indent=2))
if __name__=='__main__':
 for n in sys.argv[1:]:persistence(n)
