from evalproto import *
from paths21 import LOGICAL21
from collections import defaultdict
from budget21 import PARENT
from paths14b import WEIGHT,SHA
from step0c import INPUT
from collect17 import lines,save_lines
from datetime import datetime,timezone
R=D.parent/'R17'
def lock():
    old=read(R/'plans/run.json')
    assert old['signature']==canonical(old['spec'])
    ref=old['spec']['inference']
    assert digest(WEIGHT)==ref['model_sha256']==SHA and read(WEIGHT.with_suffix('.json'))['step']==10850
    assert digest(R/'weights/router.pt')==PARENT==ref['router_sha256']
    assert digest(STATS)==OFFICIAL_STATS_SHA==ref['stats_sha256']
    assert ref['protocol_sha256']==canonical(P)
    spec=dict(name='LIBERO R21',harness=[COMMIT,harness()],reference=ref,
      old={str(x.relative_to(R)):digest(x) for x in [R/s for s in ('RETURN.md','plans/run.json','plans/roots.jsonl','plans/anchors.jsonl','plans/branches.jsonl','weights/router.pt','results/labels.csv','checks/collection.json','checks/disjoint.json','src/dynamic17.py','src/env17.py','src/collect17.py','src/rootutil17.py')]},
      plans=LOGICAL21,selector='lexicographic first nonempty max, V=complement; id 0=A, 1..20=B, 21..40=F, 41..60=S. Raw g>0 for B, else A',
      frozen='F5 step 10850 merged EMA, min/max, N=2 d=.5 H=E=8 FP32 BF16 autocast original attention. R17 selector, input transforms, Gate and h=64 post SiLU',
      collection='all R17 train/dev anchors, replay native original-slot prefix with fixed fixture reset. F,S once <=8 steps then fresh P42 through remaining limit. Keep ties, harm, equal commands and timeouts. No official inputs for learning.',
      quality='before production 4 suites x 3 segments x 4 slots A and B, cover gripper transitions. In production check each prefix, replay A suffix for hash([21044,root])%100==0 or per-task minimum, segment hash([21045,root])%3.',
      fit='train 2x(64+1) CPU fp64 weighted MSE ridge=1 no bias penalty. weights 1/tasks/roots/anchors. train weighted std floor 1e-6, fold to FP32. yF=RF-RA yS=RS-RA',
      decisions='max(fF+eta,max(0,g),fS-eta), ties 42 39 45, fail nonfinite. eta FP32 lex minimize abs(mean-42), abs(eta),eta, dev segment planning counts only. No success used',
      control='Shuffle own U,g,42 logic and full router, largest remainder by weighted dev frequency, ties lower tier, 10000 cards PCG64 SHA256 JSON [21042,"suite/task_id/init_id"] per episode, zero-based request',
      formal='Adaptive,Shuffle only, 500 frozen waves x4 per case. Official 0..49. 30 settling, limits 400,400,400,700. environment/noise 42. Cold repeatA/B waves excluded. No refill, no score-dependent repeats.',
      primary='Adaptive - R17',mechanism='Adaptive - Shuffle',other=['BS2-42','P42','F60'],
      stats='all and Long Adaptive positive W/L paired 20000 within-task bootstraps seed 42 percentile CI, exact two-sided McNemar. Check task/init/wave/slot/stable/frame/noise. No equivalence inference.',
      cost='active requests only 42+3*(n45-n39)/n. B4 physical separate 36+|union A|+|union B|. R17 margin .10. Shuffle both within .10 of 42 and each other and all frequencies within .02. Interpretation only.',
      timing='same GPU 120 real inputs 0,17,34 x40. F60 P42 BS2-42 R17 Adaptive Shuffle and forced39/42/45 full router. Rotate forward/reverse, 20 warmups each, 120 measured, paired 20000 seed42; separate profiling; B1_PENDING until measured')
    out=D/'plans/protocol.json'
    atomic(out,dict(spec=spec,signature=canonical(spec)))
    roots=lines(R/'plans/roots.jsonl');anchors=lines(R/'plans/anchors.jsonl')
    groups=defaultdict(list)
    for w in range(640):
        for row in roots[4*w:4*w+4]:
            k=row['root_key']
            groups[row['suite'],row['task_id']].append((int(canonical([21044,k]),16),k,w,row['slot']))
    selected=[]
    for values in groups.values():
        for _,k,w,i in ([v for v in values if v[0]%100==0] or [min(values)]):
            selected.append(dict(wave=w,slot=i,root_key=k,j=int(canonical([21045,k]),16)%3))
    assert len(groups)==40
    smoke=[]
    for suite in SUITES:
        for w in range(640):
            if roots[4*w]['suite']!=suite:continue
            mom=read(R/f'collection/mother/{w:04d}.json')['rows']
            switches=[]
            for a in anchors[w*12:w*12+12]:
                cm=mom[a['slot']]['commands']
                for t in range(max(1,a['step']-4),min(len(cm),a['step']+5)):
                    if cm[t][-1]!=cm[t-1][-1]:switches.append([a['slot'],a['j'],t])
            if switches:
                smoke.append(dict(wave=w,suite=suite,grip=switches));break
    assert len(smoke)==4
    atomic(D/'plans/quality.json',dict(smoke=smoke,suffix=selected))
    print('LOCKED',canonical(spec),smoke,len(selected),now())
if __name__=='__main__':lock()
