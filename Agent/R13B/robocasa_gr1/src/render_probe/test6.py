from OpenGL.GL.shaders import compileProgram, compileShader
prog=compileProgram(compileShader("""
#version 430
layout(local_size_x=4) in;
layout(binding=0) uniform sampler2DMS tex;
layout(std430,binding=1) buffer D{uint pixels[];};
void main(){
    int i=int(gl_GlobalInvocationID.x);
    pixels[i]=packUnorm4x8(texelFetch(tex,ivec2(1162,792),i));
}""",g.GL_COMPUTE_SHADER))
buf=g.glGenBuffers(1)
g.glBindBufferBase(g.GL_SHADER_STORAGE_BUFFER,1,buf)
g.glBufferData(g.GL_SHADER_STORAGE_BUFFER,16,None,g.GL_DYNAMIC_READ)
def make_texture(samples,fmt,fixed):
    t=g.glGenTextures(1)
    g.glBindTexture(g.GL_TEXTURE_2D_MULTISAMPLE,t)
    g.glTexImage2DMultisample(g.GL_TEXTURE_2D_MULTISAMPLE,samples,fmt,1280,800,fixed)
    g.glBindTexture(g.GL_TEXTURE_2D_MULTISAMPLE,0)
    return t
tex=make_texture(4,g.GL_RGBA8,True)
depth=make_texture(4,g.GL_DEPTH32F_STENCIL8,True)
def bind(fb,attachment,t):
    g.glBindFramebuffer(g.GL_FRAMEBUFFER,fb)
    g.glFramebufferTexture2D(g.GL_FRAMEBUFFER,attachment,g.GL_TEXTURE_2D_MULTISAMPLE,t,0)
    g.glBindFramebuffer(g.GL_FRAMEBUFFER,con.offFBO)
other=g.glGenFramebuffers(1)
bind(other,g.GL_COLOR_ATTACHMENT0,tex)
def fetch():
    g.glBindFramebuffer(g.GL_READ_FRAMEBUFFER,con.offFBO)
    g.glBindFramebuffer(g.GL_DRAW_FRAMEBUFFER,other)
    g.glBlitFramebuffer(0,0,1280,800,0,0,1280,800,g.GL_COLOR_BUFFER_BIT,g.GL_NEAREST)
    g.glBindFramebuffer(g.GL_FRAMEBUFFER,con.offFBO)
    g.glBindTexture(g.GL_TEXTURE_2D_MULTISAMPLE,tex)
    g.glUseProgram(prog)
    g.glDispatchCompute(1,1,1)
    g.glMemoryBarrier(g.GL_ALL_BARRIER_BITS)
    pixels=np.frombuffer(g.glGetBufferSubData(g.GL_SHADER_STORAGE_BUFFER,0,16),dtype=np.uint8).reshape(4,4).tolist()
    g.glUseProgram(0)
    g.glBindTexture(g.GL_TEXTURE_2D_MULTISAMPLE,0)
    return str(pixels)
def inspect4(tag,n=36):
    c=collections.Counter()
    for _ in range(n):
        a=render()
        c[digest(a),fetch()]+=1
    print(tag,c)
g.glEnable(g.GL_SAMPLE_MASK)
for mask in (1,4,8,3,12,5,10,7,14,15):
    g.glSampleMaski(0,mask)
    inspect4('mask'+str(mask),26)
g.glDisable(g.GL_SAMPLE_MASK)
for state in (g.GL_POLYGON_SMOOTH,g.GL_ALPHA_TEST,g.GL_SAMPLE_ALPHA_TO_COVERAGE,g.GL_SAMPLE_ALPHA_TO_ONE,g.GL_COLOR_LOGIC_OP):
    g.glEnable(state)
    sample('state'+str(state),30)
    g.glDisable(state)
g.glProvokingVertex(g.GL_FIRST_VERTEX_CONVENTION)
sample('first',35)
g.glProvokingVertex(g.GL_LAST_VERTEX_CONVENTION)
sample('last',35)
