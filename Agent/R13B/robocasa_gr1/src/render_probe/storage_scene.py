def check(label,n=24):
    arr=[render() for i in range(n)]
    delta=np.abs(arr[0].astype('i')-rgb)
    b=policy(rgb).astype('i')
    a=np.stack(arr)
    print('MODE',label,'raw',len(set(map(digest,arr))),'rgb',len(set(digest(policy(x)) for x in arr)),'variable',np.any(a.min(0)!=a.max(0),axis=2).sum(),'delta',np.any(delta,axis=-1).sum(),delta.max(),'outside',np.count_nonzero(delta[:410]),'input_diff',np.count_nonzero(policy(arr[0])-b),'sha',digest(policy(arr[0]))[:14],flush=True)
check('stock')
for v in [0x1102,0x1101,0x1100]:
    try:g.glHint(0x8534,v);check('hint'+str(v))
    except Exception as e:print('unsupported hint',str(e)[:60])
for mode in [g.GL_RGBA8,g.GL_RGB8,g.GL_SRGB8_ALPHA8,g.GL_RGB10_A2,g.GL_RGBA16,g.GL_RGBA16F,g.GL_RGBA32F,g.GL_RGBA8]:
    for t in ('tex','rbo'):
        try:
            g.glBindFramebuffer(g.GL_FRAMEBUFFER,con.offFBO)
            if t=='tex':
                name=g.glGenTextures(1)
                g.glBindTexture(g.GL_TEXTURE_2D_MULTISAMPLE,name)
                g.glTexStorage2DMultisample(g.GL_TEXTURE_2D_MULTISAMPLE,4,mode,1280,800,True)
                g.glBindTexture(g.GL_TEXTURE_2D_MULTISAMPLE,0)
                g.glFramebufferTexture2D(g.GL_FRAMEBUFFER,g.GL_COLOR_ATTACHMENT0,g.GL_TEXTURE_2D_MULTISAMPLE,name,0)
            else:
                name=g.glGenRenderbuffers(1)
                g.glBindRenderbuffer(g.GL_RENDERBUFFER,name)
                g.glRenderbufferStorageMultisample(g.GL_RENDERBUFFER,4,mode,1280,800)
                g.glBindRenderbuffer(g.GL_RENDERBUFFER,0)
                g.glFramebufferRenderbuffer(g.GL_FRAMEBUFFER,g.GL_COLOR_ATTACHMENT0,g.GL_RENDERBUFFER,name)
            assert g.glCheckFramebufferStatus(g.GL_FRAMEBUFFER)==g.GL_FRAMEBUFFER_COMPLETE
            check(t+str(mode))
            if t=='tex' and mode==g.GL_RGBA8:
                g.glBindImageTexture(0,name,0,False,0,g.GL_READ_WRITE,g.GL_RGBA8)
                check('asimage')
                g.glBindImageTexture(0,0,0,False,0,g.GL_READ_WRITE,g.GL_RGBA8)
        except Exception as e:print('unsupported',t,str(mode),str(e)[:130])
        finally:
            g.glBindFramebuffer(g.GL_FRAMEBUFFER,con.offFBO)
            g.glFramebufferRenderbuffer(g.GL_FRAMEBUFFER,g.GL_COLOR_ATTACHMENT0,g.GL_RENDERBUFFER,con.offColor)
            if t=='tex':g.glDeleteTextures(1,[name])
            else:g.glDeleteRenderbuffers(1,[name])
check('stock2')
