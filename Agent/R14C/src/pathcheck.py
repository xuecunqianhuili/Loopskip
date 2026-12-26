"""Independent static mask and multiplicity checks."""
from collections import Counter
from proto14 import *
def build():
    from paths14b import plan_for
    pre=[0,1,2]
    d12=pre+list(range(21,30))
    d24=pre+list(range(9,30))
    d30=list(range(30))
    refs=read(D.parent/'R14B/plans/paths.json')
    plans={c:plan_for(c) for c in GROUPS+ARCHIVE}
    for c in ARCHIVE:assert plans[c]==refs[c]
    cases=[
      ('BS5-90','P90-B',[d12,d12,d12,d24,d30],
       [d12,d12,pre+[9,10,11]+list(range(21,30)),pre+list(range(12,30)),d30],[12,12,15,21,30],10),
      ('BS2-42','P42',[d12,d30],
       [pre+[3,4,5]+list(range(21,30)),pre+list(range(6,30))],[15,27],5)]
    count=lambda x:Counter(s for step in x for s in step)
    for c,r,ref,path,lens,n in cases:
        assert plans[c]['steps_slots']==path and plans[r]['steps_slots']==ref
        assert list(map(len,path))==lens and all(step==sorted(set(step)) for step in path)
        assert count(path)==count(ref)
        assert Counter((s-3)%6+1 for step in path for s in step if 3<=s<=26)==Counter({b:n for b in range(1,7)})
        assert sum(0<len(set(step)&set(range(a,a+6)))<6 for step in path for a in (3,9,15,21))==2
    assert plans[GROUPS[0]]['steps_slots'][2]!=plans[GROUPS[1]]['steps_slots'][0]
    return plans,dict(formal=GROUPS,reference_only=ARCHIVE,calls={k:v['depths'] for k,v in plans.items()},
       pairs=[['BS5-90','P90-B','F150'],['BS2-42','P42','F60']],seed=42,tests='exploratory')
def fixed(path,data):
    if path.exists(): assert read(path)==data,path
    else: atomic(path,data)
def seal(path,data):
    fixed(path,data)
    line=digest(path)+'  '+path.name+'\n'
    h=path.with_suffix('.sha256')
    if h.exists():assert h.read_text()==line
    else:atomic(h,line.encode(),raw=True)
if __name__=='__main__':
    for n,q in zip(['paths','comparisons'],build()):seal(PL/(n+'.json'),q)
    print('static PASS')
