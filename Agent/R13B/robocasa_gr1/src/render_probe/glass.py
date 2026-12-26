p=Path(__file__).parent
exec((Path(os.environ['D'])/'src/render_probe/locate_scene.py').read_text().split('for f in (mj.mjtRndFlag')[0])
q=scn.geoms[which.most_common(1)[0][0]]
assert q.segid==162 and q.objid==331
print('mesh',q.dataid,model.mesh_facenum[q.dataid//2],model.mesh_vertnum[q.dataid//2],'list',con.baseMesh,con.rangeMesh,flush=True)
alpha=q.rgba[3]
for f in (g.GL_DITHER,g.GL_MULTISAMPLE,g.GL_SAMPLE_ALPHA_TO_COVERAGE):
    print('enabled',f,g.glIsEnabled(f))
g.glDisable(g.GL_DITHER)
summarise('ditheroff',22)
g.glEnable(g.GL_DITHER)
q.rgba[3]=0
summarise('transparent-hidden')
flag(seg,1);flag(col,1)
u=render().astype(int)
ids=u[:,:,0]+256*u[:,:,1]+65536*u[:,:,2]-1
print('behind',Counter(ids[y,x].tolist()).most_common(10),flush=True)
flag(seg,0);flag(col,0)
q.rgba[3]=1.
summarise('opaque')
q.rgba[3]=alpha
for j in range(0,scn.ngeom):
    obj=scn.geoms[j]
    if obj.objtype==5 and 'microwave' in model.geom(obj.objid).name and obj.rgba[3]<1.0:
        print('alpha',j,obj.objid,model.geom(obj.objid).name,obj.rgba,obj.dataid,flush=True)
g.glEnable(g.GL_SAMPLE_SHADING)
g.glMinSampleShading(1.0)
summarise('persample',25)
g.glDisable(g.GL_SAMPLE_SHADING)
summarise('restore')
