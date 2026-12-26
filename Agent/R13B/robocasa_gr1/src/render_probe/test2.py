model=sim.model._model
ids=np.array(con.mat_texid).reshape(-1,int(mj.mjtTextureRole.mjNTEXROLE))
print('matlist',[(k,model.material(k).name,row.tolist()) for k,row in enumerate(ids[:model.nmat]) if max(row)>=0][:50])
print('textures',[(t,model.texture(t).name,model.tex_width[t],model.tex_height[t]) for t,_,*opts in textures][:50])
g.glBindTexture(target,0)
# ID-color diagnostic
scn.flags[mj.mjtRndFlag.mjRND_SEGMENT]=1
scn.flags[mj.mjtRndFlag.mjRND_IDCOLOR]=1
rgb=render()[7,1162].astype(int)
segid=rgb[0]+rgb[1]*256+rgb[2]*65536-1
print("idcolor",rgb,segid)
scn.flags[mj.mjtRndFlag.mjRND_SEGMENT]=0
scn.flags[mj.mjtRndFlag.mjRND_IDCOLOR]=0
for j,geom in enumerate(scn.geoms[:scn.ngeom]):
    if geom.segid==segid:
        print("geom",j,geom.objid,geom.objtype,geom.matid,ids[geom.matid],geom.type,geom.rgba)
for i,tid,an,mi,ma in textures:
    g.glBindTexture(target,tid)
    g.glTexParameterf(target,g.GL_TEXTURE_MIN_FILTER,g.GL_NEAREST)
    g.glTexParameterf(target,g.GL_TEXTURE_MAG_FILTER,g.GL_NEAREST)
    x=render()[7,1162].copy()
    if abs(x.astype(int)-scene[7,1162]).sum()>1:
        print('hit',i,tid,x)
        active=tid
    g.glTexParameterf(target,g.GL_TEXTURE_MIN_FILTER,mi)
    g.glTexParameterf(target,g.GL_TEXTURE_MAG_FILTER,ma)
if 'active' not in globals():active=None
print('active',active)
if active:
    g.glBindTexture(target,active)
    for p in range(9):
        print('level',p,[g.glGetTexLevelParameteriv(target,p,v) for v in (g.GL_TEXTURE_WIDTH,g.GL_TEXTURE_HEIGHT,g.GL_TEXTURE_INTERNAL_FORMAT)])
    for f in (1.00001,1.01,1.25,2.):
        g.glBindTexture(target,active)
        g.glTexParameterf(target,0x84fe,f)
        sample('aniso'+str(f),36)
    g.glBindTexture(target,active)
    g.glTexParameterf(target,0x84fe,1.)
    for f in (0.000001,0.0001,0.001,-0.000001,-0.001):
        g.glBindTexture(target,active)
        g.glTexParameterf(target,g.GL_TEXTURE_LOD_BIAS,f)
        sample('diag_lod'+str(f),36)
    g.glBindTexture(target,active)
    g.glTexParameterf(target,g.GL_TEXTURE_LOD_BIAS,0.)
sample('restore',36)
