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
    how=split
    split=False
    if how:
        for k,tri in enumerate((order[:3],order[3:])):
            order=tri
            if k and how==2:g.glFinish()
            if how==3:g.glPolygonOffset(0,0) if k else g.glPolygonOffset(1,0)
            if how==4:
                if not k:
                    g.glPushAttrib(g.GL_ENABLE_BIT)
                    g.glEnable(g.GL_ALPHA_TEST)
                else:g.glPopAttrib()
            g.glBegin(g.GL_TRIANGLES)
            emit()
            g.glEnd()
    else:
        g.glBegin(prim)
        emit()
        g.glEnd()
    g.glEndList()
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
ref=series("stock",26,8)
for order,how in [((2,3,0,1),0),((0,1,2,0,2,3),1),((0,1,2,0,2,3),2),((0,2,3,0,1,2),1),((2,3,0,2,0,1),1),((0,1,2,0,2,3),4)]:
    compile_list(order,how)
    sample(str((order,how)),24)
    series(str((order,how)),26,8)
