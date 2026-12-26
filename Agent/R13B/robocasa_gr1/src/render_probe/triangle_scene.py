exec((Path(os.environ['D'])/'src/render_probe/locate_scene.py').read_text().split('for f in (mj.mjtRndFlag')[0])
q=scn.geoms[which.most_common(1)[0][0]]
slot=con.baseMesh+q.dataid
idx=model.geom_dataid[q.objid]
n=model.mesh_facenum[idx]
print('mesh',q.dataid,idx,model.mesh(idx).name,n,model.mesh_vertnum[idx],model.mesh_texcoordadr[idx],flush=True)
assert 2*idx==q.dataid and n>0 and g.glIsList(slot) and model.mesh_texcoordadr[idx]>=0
sl=slice(model.mesh_faceadr[idx],model.mesh_faceadr[idx]+n)
xyz=model.mesh_vert[model.mesh_vertadr[idx]+model.mesh_face[sl]]
uv=model.mesh_texcoord[model.mesh_texcoordadr[idx]+model.mesh_facetexcoord[sl]]
ns=model.mesh_normal[model.mesh_normaladr[idx]+model.mesh_facenormal[sl]]
def construct(step,mode):
    g.glNewList(slot,g.GL_COMPILE)
    for start in range(0,n,step):
        if mode==1:
            g.glPushAttrib(g.GL_COLOR_BUFFER_BIT)
            g.glAlphaFunc(g.GL_ALWAYS,float((start//step)%2))
            g.glEnable(g.GL_ALPHA_TEST)
        if mode==2:
            g.glPushMatrix()
        g.glBegin(g.GL_TRIANGLES)
        for j in range(start,min(n,start+step)):
            for k in range(3):
                g.glTexCoord2fv(uv[j,k])
                g.glNormal3fv(ns[j,k])
                g.glVertex3fv(xyz[j,k])
        g.glEnd()
        if mode==1:g.glPopAttrib()
        if mode==2:g.glPopMatrix()
    g.glEndList()
    assert g.glGetError()==g.GL_NO_ERROR
for step,mode in [(n,0),(16,0),(1,0),(1,1),(1,2)]:
    construct(step,mode)
    test=render()
    delta=np.abs(rgb.astype(int)-test.astype(int))
    print('GL-list',step,mode,'delta pixels',np.any(delta,axis=-1).sum(),delta.max(),'outside',(delta[0:410]>0).sum(),flush=True)
    summarise('submit-'+str(step)+'-'+str(mode),48)
