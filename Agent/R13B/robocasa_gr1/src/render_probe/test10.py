from OpenGL.GL.shaders import compileProgram,compileShader
src="""
#version 430
layout(local_size_x=16,local_size_y=16) in;
layout(rgba8,binding=0) uniform readonly image2DMS previous;
layout(rgba8,binding=1) uniform writeonly image2DMS current;
layout(location=0) uniform int mask;
void main() {
    ivec2 pos=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(pos,imageSize(current))))return;
    for(int i=0;i<4;i++) if((mask & (1<<i))!=0)
        imageStore(current,pos,i,imageLoad(previous,pos,i));
}
"""
prog=compileProgram(compileShader(src,g.GL_COMPUTE_SHADER))
def make():
    t=g.glGenTextures(1)
    g.glBindTexture(g.GL_TEXTURE_2D_MULTISAMPLE,t)
    g.glTexStorage2DMultisample(g.GL_TEXTURE_2D_MULTISAMPLE,4,g.GL_RGBA8,1280,800,True)
    g.glBindTexture(g.GL_TEXTURE_2D_MULTISAMPLE,0)
    return t
a,b=make(),make()
def attach(t):
    g.glBindFramebuffer(g.GL_FRAMEBUFFER,con.offFBO)
    g.glFramebufferTexture2D(g.GL_FRAMEBUFFER,g.GL_COLOR_ATTACHMENT0,g.GL_TEXTURE_2D_MULTISAMPLE,t,0)
def merge(aa,bb,mask):
    g.glMemoryBarrier(g.GL_ALL_BARRIER_BITS)
    g.glBindImageTexture(0,aa,0,False,0,g.GL_READ_ONLY,g.GL_RGBA8)
    g.glBindImageTexture(1,bb,0,False,0,g.GL_WRITE_ONLY,g.GL_RGBA8)
    g.glUseProgram(prog)
    g.glUniform1i(0,mask)
    g.glDispatchCompute(80,50,1)
    g.glUseProgram(0)
    g.glMemoryBarrier(g.GL_ALL_BARRIER_BITS)
def render():
    g.glEnable(g.GL_SAMPLE_MASK)
    for idx,mask in enumerate(masks):
        attach(a if idx else b)
        g.glSampleMaski(0,mask)
        mj.mjr_render(viewport,scn,con)
        if idx:merge(a,b,mask & ~masks[0])
    g.glDisable(g.GL_SAMPLE_MASK)
    g.glSampleMaski(0,0xffffffff)
    attach(b)
    return ctx.read_pixels(1280,800)[::-1]

origcell=sample.__closure__[sample.__code__.co_freevars.index("render")]
old=origcell.cell_contents
origcell.cell_contents=render
for masks in ((3,13),(5,11),(7,9),(11,5),(13,3),(7,11),(15,15)):
    sample(str(masks),26)
origcell.cell_contents=old
g.glBindFramebuffer(g.GL_FRAMEBUFFER,con.offFBO)
g.glFramebufferRenderbuffer(g.GL_FRAMEBUFFER,g.GL_COLOR_ATTACHMENT0,g.GL_RENDERBUFFER,con.offColor)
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
