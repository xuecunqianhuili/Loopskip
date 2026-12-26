model=env.env.sim.model._model
def summarise(label,n=26):
    res=np.stack([render() for j in range(n)])
    pol=np.stack([policy(a) for a in res])
    lo=res.min(0); hi=res.max(0)
    y,x=np.where(np.any(lo!=hi,axis=-1))
    a,b=np.where(np.any(pol.min(0)!=pol.max(0),axis=-1))
    print('summary',label,'raw',len(set(map(digest,res))),'rgb',len(set(map(digest,pol))),'pixels',len(x),'maxdelta',int((hi-lo).max()),'policy',list(zip(a,b))[:15],flush=True)
    return y,x
y,x=summarise('full',48)
def flag(f,k):
    tmp=scn.flags[f]; scn.flags[f]=k
    return tmp
seg=mj.mjtRndFlag.mjRND_SEGMENT
col=mj.mjtRndFlag.mjRND_IDCOLOR
flag(seg,1);flag(col,1)
u=render().astype(int)
ids=u[:,:,0]+256*u[:,:,1]+65536*u[:,:,2]-1
which=Counter(ids[y,x].tolist())
print('segids',which.most_common(24),flush=True)
flag(seg,0);flag(col,0)
for j,geom in enumerate(scn.geoms[:scn.ngeom]):
    if geom.segid in which:
        print('geom',j,'seg',geom.segid,'hits',which[geom.segid],'id',geom.objid,'type',geom.objtype,'mat',geom.matid,geom.type,geom.dataid,'name',model.geom(geom.objid).name,'body',model.body(model.geom_bodyid[geom.objid]).name,'rgba',geom.rgba,flush=True)
for f in (mj.mjtRndFlag.mjRND_SHADOW,mj.mjtRndFlag.mjRND_REFLECTION,mj.mjtRndFlag.mjRND_FOG):
    if scn.flags[f]:
        last=flag(f,0)
        summarise(str(f))
        flag(f,last)
for j,geom in enumerate(scn.geoms[:scn.ngeom]):
    if geom.segid in which and which[geom.segid]>3:
        other=[(o,o.rgba.copy()) for i,o in enumerate(scn.geoms[:scn.ngeom]) if i!=j]
        for o,_ in other:o.rgba[3]=0.
        summarise('alone-'+str(j))
        for o,c in other:o.rgba[:]=c
        mat=geom.matid;geom.matid=-1
        summarise('no-material-'+str(j))
        geom.matid=mat
summarise('after')
