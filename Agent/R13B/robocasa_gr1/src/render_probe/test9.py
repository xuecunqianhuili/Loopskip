g.glBindFramebuffer(g.GL_FRAMEBUFFER,con.offFBO)
orig=g.glGetIntegerv(g.GL_DRAW_BUFFER)
print('draw',orig)
rb=g.glGenRenderbuffers(1)
for fmt in (g.GL_RGBA8,g.GL_RGB10_A2,g.GL_R8,g.GL_RGBA32F):
    g.glBindRenderbuffer(g.GL_RENDERBUFFER,rb)
    g.glRenderbufferStorageMultisample(g.GL_RENDERBUFFER,4,fmt,1280,800)
    g.glFramebufferRenderbuffer(g.GL_FRAMEBUFFER,g.GL_COLOR_ATTACHMENT1,g.GL_RENDERBUFFER,rb)
    g.glDrawBuffers(2,[g.GL_COLOR_ATTACHMENT0,g.GL_COLOR_ATTACHMENT1])
    print('draws',g.glGetIntegerv(g.GL_DRAW_BUFFER1))
    sample('MRT'+str(fmt),35)
    print('draws',g.glGetIntegerv(g.GL_DRAW_BUFFER1))
    g.glDrawBuffer(g.GL_COLOR_ATTACHMENT0)
g.glFramebufferRenderbuffer(g.GL_FRAMEBUFFER,g.GL_COLOR_ATTACHMENT1,g.GL_RENDERBUFFER,0)
g.glDeleteRenderbuffers(1,[rb])
for cap in (g.GL_SAMPLE_MASK,g.GL_RASTERIZER_DISCARD):
    if cap==g.GL_RASTERIZER_DISCARD:break
    g.glEnable(cap)
    for mask in (0xffffffff,0xffffffef,0xf0f0f0ff):
        g.glSampleMaski(0,mask)
        sample('mask'+str(mask),36)
    g.glDisable(cap)
for c in (1.,0.,0.5):
    g.glClearColor(c,c,c,c)
    sample('clear'+str(c),30)
