cam=[c.pos.copy() for c in scn.camera]
def move(idx):
    for i,c in enumerate(scn.camera):
        c.pos[:]=cam[i]+np.array([idx*.000071,idx*.00017,idx*.00009])
def series(tag,n=35,r=12):
    allhash=[]
    for idx in range(n):
        move(idx)
        imgs=set()
        crops=set()
        for j in range(r):
            a=render()
            imgs.add(digest(a))
            crops.add(digest(a[310:770,110:1130]))
        allhash.append((imgs,crops))
    move(0)
    print(tag,'unstable',[(k,len(x),len(y)) for k,(x,y) in enumerate(allhash) if len(x)>1][:12],'total',sum(len(x)>1 for x,y in allhash),'different',[(j,len(x)) for j,(x,y) in enumerate(allhash) if ref and not x.intersection(ref[j][0])][:16],'different_crops',[j for j,(x,y) in enumerate(allhash) if ref and not y.intersection(ref[j][1])][:16])
    return allhash
ref=None
from ordered_boxes import ordered_boxes
ref=series("stock",64,4)
ordered_boxes(ctx)
sample("rebuilt",96)
series("two batches",64,8)
