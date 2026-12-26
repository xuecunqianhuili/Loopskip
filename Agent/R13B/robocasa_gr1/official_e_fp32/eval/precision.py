"""Use FP32 storage only for the transient MSAA colour renderbuffer.

All cameras, depth and stencil, sample count, scene geometry, lighting, source
alpha and the native RGBA8 resolve and uint8 readback remain in MuJoCo.
"""
def install(ctx):
    from OpenGL import GL as gl
    con=ctx.con
    if int(gl.glGetIntegerv(gl.GL_DRAW_FRAMEBUFFER_BINDING)) != con.offFBO:
        raise RuntimeError('wrong draw target for GR1')
    current=int(gl.glGetIntegerv(gl.GL_RENDERBUFFER_BINDING))
    def value(tag):
        return int(gl.glGetRenderbufferParameteriv(gl.GL_RENDERBUFFER,tag))
    try:
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER,con.offColor)
        dims=(value(gl.GL_RENDERBUFFER_WIDTH),value(gl.GL_RENDERBUFFER_HEIGHT))
        count=value(gl.GL_RENDERBUFFER_SAMPLES)
        if (dims,count,value(gl.GL_RENDERBUFFER_INTERNAL_FORMAT))!=((con.offWidth,con.offHeight),4,gl.GL_RGBA8):
            raise RuntimeError('unexpected MuJoCo MSAA target')
        gl.glRenderbufferStorageMultisample(gl.GL_RENDERBUFFER,count,gl.GL_RGBA32F,*dims)
        if (value(gl.GL_RENDERBUFFER_INTERNAL_FORMAT)!=gl.GL_RGBA32F or value(gl.GL_RENDERBUFFER_SAMPLES)!=count
            or gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER)!=gl.GL_FRAMEBUFFER_COMPLETE):
            raise RuntimeError('incomplete FP32 MSAA target')
        ctx._msaa_fp32=(dims,count)
    finally:
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER,current)
