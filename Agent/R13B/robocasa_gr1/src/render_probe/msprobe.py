exec((Path(os.environ['D'])/'src/render_probe/locate_scene.py').read_text().split("y,x=summarise(")[0])
mesh=[a for a in scn.geoms[:scn.ngeom] if a.type==mj.mjtGeom.mjGEOM_MESH and 0<a.rgba[3]<1 and a.dataid>=0]
slots={con.baseMesh+a.dataid:a for a in mesh}
print("TRANS",[(k,v.dataid,v.rgba[3]) for k,v in slots.items()],flush=True)
orig={}
for k,v in slots.items():
    assert g.glIsList(k)
    orig[k]=g.glGenLists(1)
    g.glNewList(orig[k],g.GL_COMPILE)
    g.glEndList()
# Switch mjrContext.baseMesh via geometry ids to call a new list delegating to the old ones.
def wrap(mode):
    for k,v in slots.items():
        g.glNewList(orig[k],g.GL_COMPILE)
        g.glPushAttrib(g.GL_COLOR_BUFFER_BIT|g.GL_MULTISAMPLE_BIT|g.GL_ENABLE_BIT)
        if mode=='alpha':g.glColorMask(True,True,True,False)
        if mode=='func':g.glBlendFuncSeparate(g.GL_SRC_ALPHA,g.GL_ONE_MINUS_SRC_ALPHA,g.GL_ZERO,g.GL_ONE)
        if mode=='max':g.glBlendEquationSeparate(g.GL_FUNC_ADD,g.GL_MAX)
        if mode=='cov':g.glEnable(g.GL_SAMPLE_COVERAGE);g.glSampleCoverage(1.0,False)
        if mode=='glsample':g.glEnable(g.GL_SAMPLE_MASK);g.glSampleMaski(0,15)
        if mode=='maskall':g.glEnable(g.GL_SAMPLE_MASK);g.glSampleMaski(0,0xffffffff)
        if mode=='alpha_test':g.glEnable(g.GL_ALPHA_TEST);g.glAlphaFunc(g.GL_ALWAYS,1.0)
        if mode=='scissor':g.glEnable(g.GL_SCISSOR_TEST)
        if mode in ('half','quarters'):
            g.glEnable(g.GL_SAMPLE_COVERAGE)
            for invert in (False,True):
                g.glSampleCoverage(0.5,invert)
                g.glCallList(k)
        else:g.glCallList(k)
        g.glPopAttrib()
        g.glEndList()
        assert g.glGetError()==g.GL_NO_ERROR
def test(mode,N=24):
    wrap(mode)
    arr=[]
    for j in range(N):
        x=render()
        arr.append(x)
    delta=np.abs(arr[0].astype('i')-rgb)
    a=np.stack(arr)
    print('MODE',mode,'raw',len(set(map(digest,arr))),'rgb',len(set(digest(policy(x)) for x in arr)),'variable',np.any(a.min(0)!=a.max(0),axis=2).sum(),'delta',np.any(delta,axis=-1).sum(),delta.max(),'outside',np.count_nonzero(delta[:410]),'sha',digest(policy(arr[0]))[:14],flush=True)
test('control')
for o in mesh:o.dataid=orig[con.baseMesh+o.dataid]-con.baseMesh
for mode in ['orig','alpha','func','max','cov','glsample','maskall','alpha_test','half','orig']:
    test(mode,32)
