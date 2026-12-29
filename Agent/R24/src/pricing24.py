"""Update per-environment memory from observed per-family renderer PIDs. No score access."""
from common24 import *
def family(cell):
    return 2 if 6<=cell<24 else 1 if cell in (0,1,2,5) else 0
def child_cells(a):
    return {child['pid']:item['cell'] for item in a for child in [get('state/child/'+item['attempt']+'.json')]
            if child and child['birth'] and child['birth']==birth(child['pid']) and child['model']==item['pid']}
def update(a,cards):
    cells=child_cells(a)
    peaks=get('state/egl_classes.json').get('peaks',[0]*3)
    old=list(peaks)
    for g in cards.values():
        for pid,(amt,_) in g['ours'].items():
            if int(pid) not in cells:continue
            c=family(cells[int(pid)])
            peaks[c]=max(amt,peaks[c])
    if peaks!=old:
        put('state/egl_classes.json',dict(peaks=peaks,at=now()))
        log('logs/egl.jsonl',before=old,peaks=peaks)
def price(a):
    if not Path('checks/egl_classes.json').exists():return max(2600,get('state/egl.json').get('peak',0)+300)
    i=family(a.get('cell',-1))
    return max([2600,2304,2048][i],get('state/egl_classes.json').get('peaks',[0]*3)[i]+300)
if __name__=='__main__':
    f=D.parent/'R22/checks/eglprofile.json'
    check(sha(f)=='a31b57e93b315d4796a074cd0ae7f0a36fa0cd601ced84af701931a53b6ef44b','price source')
    cells={}
    for p in Path('control/attempts').glob('*.json'):
        j=read(p)
        if j['split']=='official':
            q=get('state/child/'+p.name)
            if q:cells[q['pid']]=j['cell']
    peaks=[0]*24; n=[0]*24
    data=Path('logs/samples.jsonl').read_bytes()
    for l in data.splitlines():
        for g in json.loads(l)['cards'].values():
            for pid,(amt,_) in g['ours'].items():
                if int(pid) not in cells:continue
                c=cells[int(pid)]
                peaks[c]=max(peaks[c],amt);n[c]+=1
    check(min(n)>=10 and all(peaks),'need actual observations for each task')
    high=[max(peaks[c] for c in range(24) if family(c)==i) for i in range(3)]
    put('checks/egl_classes.json',dict(source=str(f),sha256=sha(f),prefix_bytes=len(data),samples_sha256=hashlib.sha256(data).hexdigest(),
        measurements=n,observed=peaks,high=high,charge=[max(x,y+300) for x,y in zip([2600,2304,2048],high)]),True)
    put('state/egl_classes.json',dict(peaks=high,at=now()))
    print(high)
