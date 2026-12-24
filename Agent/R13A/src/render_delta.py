from pathlib import Path
import numpy as np, json,itertools,sys
runs=sorted(Path(sys.argv[1]).glob('*/model.json'))
seen=set()
for p,q in itertools.combinations(runs,2):
 a,b=[json.loads(z.read_text()) for z in (p,q)]
 if a['frames'][0]==b['frames'][0]:continue
 diff=[k for k in a if a[k]!=b[k]]
 key=tuple(sorted((a['frames'][0],b['frames'][0])))
 if key in seen:continue
 seen.add(key)
 x,y=[np.load(z.with_name('frames.npy'))[0].astype(int) for z in (p,q)]
 h,w=np.where((x!=y).any(2))
 print(p.parent,q.parent,[s[:10] for s in key],diff,len(h),[h.min(),h.max(),w.min(),w.max()],np.abs(x-y).max())
 print(list(zip(h[:6],w[:6],x[h[:6],w[:6]].tolist(),y[h[:6],w[:6]].tolist())))
