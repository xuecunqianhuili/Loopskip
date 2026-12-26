print("FB",con.offFBO,con.offFBO_r,con.offColor,con.offColor_r,con.offSamples)
print("transparent",[(i,geom.matid,geom.rgba) for i,geom in enumerate(scn.geoms[:scn.ngeom]) if geom.rgba[-1]<0.995][:4])
geo0=scn.geoms[59]
print('selected',geo0.rgba,geo0.pos,geo0.size)
# full/partial coverage
samples=g.glGetIntegerv(g.GL_SAMPLES)
print('samples',samples)
for mask in [1,2,4,8,15]:
    g.glSampleMaski(0,mask)
    g.glEnable(g.GL_SAMPLE_MASK)
    sample('mask'+str(mask),38)
g.glDisable(g.GL_SAMPLE_MASK)
orig_samples=con.offSamples
orig_fb=con.offFBO
g.glBindFramebuffer(g.GL_FRAMEBUFFER,orig_fb)
g.glBindRenderbuffer(g.GL_RENDERBUFFER,con.offColor)
cf=g.glGetRenderbufferParameteriv(g.GL_RENDERBUFFER,g.GL_RENDERBUFFER_INTERNAL_FORMAT)
g.glBindRenderbuffer(g.GL_RENDERBUFFER,con.offDepthStencil)
df=g.glGetRenderbufferParameteriv(g.GL_RENDERBUFFER,g.GL_RENDERBUFFER_INTERNAL_FORMAT)
print("fmt",cf,df)
for n in (0,2,4,8,4):
    if n>g.glGetIntegerv(g.GL_MAX_SAMPLES):continue
    for r,fmt in [(con.offColor,cf),(con.offDepthStencil,df)]:
        g.glBindRenderbuffer(g.GL_RENDERBUFFER,r)
        g.glRenderbufferStorageMultisample(g.GL_RENDERBUFFER,n,fmt,1280,800)
    print('FBO',n,g.glGetIntegerv(g.GL_SAMPLES),g.glCheckFramebufferStatus(g.GL_FRAMEBUFFER))
    sample('samples'+str(n),50)

