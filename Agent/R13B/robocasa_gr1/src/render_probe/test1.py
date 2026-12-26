def param(k,fn):
    for i,tid,an,mi,ma in textures:
        g.glBindTexture(target,tid)
        g.glTexParameterf(target,k,fn(an,mi,ma))
    g.glBindTexture(target,0)
param(0x84fe,lambda *_:1.)
sample('aniso1')
param(0x84fe,lambda an,*_:an)
for f in (g.GL_LINEAR,g.GL_LINEAR_MIPMAP_NEAREST,g.GL_NEAREST_MIPMAP_LINEAR):
    param(g.GL_TEXTURE_MIN_FILTER,lambda *_:f)
    sample(f)
param(g.GL_TEXTURE_MIN_FILTER,lambda a,mi,ma:mi)
sample('restore')
g.glEnable(g.GL_SAMPLE_SHADING)
for rate in (0.,0.25,0.5,1.):
    g.glMinSampleShading(rate)
    sample('shading'+str(rate))
g.glDisable(g.GL_SAMPLE_SHADING)
sample('end')
