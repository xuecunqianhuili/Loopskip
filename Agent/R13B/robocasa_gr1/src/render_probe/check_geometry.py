from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
from collections import Counter
import itertools
import sys
from ordered_boxes import ordered_boxes
con=NS(rangeBuiltin=8,offSamples=4,baseBuiltin=515)
ctx=NS(con=con,model=NS(_model=NS(vis=NS(quality=NS(numquads=4)))))
geom=[]
normal=None
def append(*v):geom[-1].append((normal,tuple(v)))
def update(*v):
    global normal
    normal=tuple(v)
gl=Mock()
gl.glGetError.return_value=gl.GL_NO_ERROR
gl.glNormal3f.side_effect=update
gl.glVertex3f.side_effect=append
gl.glBegin.side_effect=lambda _:geom.append([])
with patch.dict(sys.modules,{"mujoco":NS(__version__="3.2.6"),"OpenGL":NS(GL=gl)}):
    ordered_boxes(ctx)
assert len(geom)==2 and all(len(v)==288 for v in geom)
expected=[[],[]]
for i,j in itertools.product(range(4),repeat=2):
    a,b,c,d=i/2-1,(i+1)/2-1,j/2-1,(j+1)/2-1
    q=(( (0,0,1),[(a,c,1),(b,c,1),(b,d,1),(a,d,1)]),
       ( (0,0,-1),[(a,d,-1),(b,d,-1),(b,c,-1),(a,c,-1)]),
       ( (1,0,0),[(1,a,c),(1,b,c),(1,b,d),(1,a,d)]),
       ( (-1,0,0),[(-1,a,d),(-1,b,d),(-1,b,c),(-1,a,c)]),
       ( (0,-1,0),[(a,-1,c),(b,-1,c),(b,-1,d),(a,-1,d)]),
       ( (0,1,0),[(a,1,d),(b,1,d),(b,1,c),(a,1,c)]))
    for normal,face in q:
        for k,tri in enumerate([(0,1,2),(0,2,3)]):
            expected[k].extend((normal,face[m]) for m in tri)
assert expected==geom
for batch in geom:
    edges=Counter()
    for p in range(0,len(batch),3):
        for a,b in itertools.combinations(batch[p:p+3],2): edges[tuple(sorted((a,b)))]+=1
    assert max(edges.values())==1
print('PASS geometry: 6 faces x 16 quads, 192 oriented triangles, correct normals, 0 shared interior edges per face per batch')
