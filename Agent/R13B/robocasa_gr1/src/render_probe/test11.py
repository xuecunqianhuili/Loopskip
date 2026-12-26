# Rebuild the same GL geometry per MuJoCo v3.2.6 render_context.c makeBuiltin().
slot=con.baseBuiltin+6
n=sim.model._model.vis.quality.numquads
print("slot",slot,"n",n,"range",con.rangeBuiltin)
def compile_list(order,split=False,coverage=False):
    d=np.float32(2./n)
    coord=[float(d*np.float32(t)-np.float32(1.)) for t in range(n+1)]
    def emit():
        for x in range(n):
            for y in range(n):
                for axis,direction in ((2,1),(2,-1),(0,1),(0,-1),(1,-1),(1,1)):
                    if split:g.glBegin(prim)
                    normal=[0,0,0]
                    normal[axis]=direction
                    g.glNormal3f(*normal)
                    forward=(axis!=1)==(direction==1)
                    for k in order:
                        point=list(normal)
                        s=int(k in (1,2))
                        t=int(k>=2)
                        point[int(axis==0)]=coord[x+s]
                        point[2-int(axis==2)]=coord[y+(t if forward else 1-t)]
                        g.glVertex3f(*point)
                    if split:g.glEnd()
    prim=g.GL_QUADS if len(order)==4 else g.GL_TRIANGLES
    g.glNewList(slot,g.GL_COMPILE)
    if coverage:g.glEnable(g.GL_SAMPLE_COVERAGE)
    for inv in ((False,True) if coverage else (None,)):
        if coverage:g.glSampleCoverage(0.5,inv)
        if not split:g.glBegin(prim)
        emit()
        if not split:g.glEnd()
    if coverage:
        g.glSampleCoverage(1.,False)
        g.glDisable(g.GL_SAMPLE_COVERAGE)
    g.glEndList()
for order in ((0,1,2,3),(0,1,2,0,2,3),(0,1,3,1,2,3),(2,3,0,1)):
    for split in [False,True]:
        compile_list(order,split)
        sample(str((order,split)),30)
compile_list((0,1,2,3),False,True)
sample('mask split',30)
