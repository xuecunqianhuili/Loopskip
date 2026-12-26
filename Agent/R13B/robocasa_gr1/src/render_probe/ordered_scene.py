exec((Path(os.environ['D'])/'src/render_probe/msprobe.py').read_text().split('def wrap(mode)')[0])
exec((Path(os.environ['D'])/'src/render_probe/storage_scene.py').read_text().split("check('stock')")[0])
query=int(g.glGenQueries(1)[0])
def single(mode,k):
    if mode=='texture':g.glTextureBarrier()
    if mode=='query':g.glBeginQuery(g.GL_SAMPLES_PASSED,query)
    if mode=='query2':g.glBeginQuery(g.GL_ANY_SAMPLES_PASSED,query)
    if mode=='asplit':g.glBlendFuncSeparate(g.GL_SRC_ALPHA,g.GL_ONE_MINUS_SRC_ALPHA,g.GL_ONE,g.GL_ZERO)
    if mode=='aneg':g.glBlendFuncSeparate(g.GL_SRC_ALPHA,g.GL_ONE_MINUS_SRC_ALPHA,g.GL_ONE,g.GL_ZERO);g.glBlendEquationSeparate(g.GL_FUNC_ADD,g.GL_FUNC_REVERSE_SUBTRACT)
    if mode=='smoothing':g.glHint(g.GL_POLYGON_SMOOTH_HINT,g.GL_NICEST)
    if mode=='norm':g.glEnable(g.GL_NORMALIZE)
    if mode=='cov':g.glEnable(g.GL_SAMPLE_ALPHA_TO_ONE);g.glDisable(g.GL_SAMPLE_ALPHA_TO_ONE)
    if mode=='sample':g.glEnable(g.GL_SAMPLE_SHADING);g.glMinSampleShading(0.0)
    if mode=='logic':g.glLogicOp(g.GL_COPY)
    g.glCallList(k)
    if mode.startswith('query'):g.glEndQuery(g.GL_SAMPLES_PASSED if mode=='query' else g.GL_ANY_SAMPLES_PASSED)
    if mode=='texture':g.glTextureBarrier()
def construct(mode):
    for k,v in slots.items():
        g.glNewList(orig[k],g.GL_COMPILE)
        g.glPushAttrib(g.GL_ALL_ATTRIB_BITS)
        single(mode,k)
        g.glPopAttrib()
        g.glEndList()
        assert g.glGetError()==g.GL_NO_ERROR
check('control')
for o in mesh:o.dataid=orig[con.baseMesh+o.dataid]-con.baseMesh
for mode in ['orig','texture','query','query2','asplit','aneg','smoothing','norm','cov','sample','logic','orig']:
    construct(mode)
    check(mode,22)
