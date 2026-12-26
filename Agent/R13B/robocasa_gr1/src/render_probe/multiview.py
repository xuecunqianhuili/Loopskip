rb=con.offColor
g.glBindRenderbuffer(g.GL_RENDERBUFFER,rb)
def val(tag):return int(g.glGetRenderbufferParameteriv(g.GL_RENDERBUFFER,tag))
w=val(g.GL_RENDERBUFFER_WIDTH);h=val(g.GL_RENDERBUFFER_HEIGHT)
oldfmt=val(g.GL_RENDERBUFFER_INTERNAL_FORMAT);count=val(g.GL_RENDERBUFFER_SAMPLES)
g.glBindRenderbuffer(g.GL_RENDERBUFFER,0)
print('STATE',w,h,oldfmt,count,flush=True)
cam=[c.pos.copy() for c in scn.camera]
def move(i):
    for j,c in enumerate(scn.camera):
        c.pos[:]=cam[j]+np.array([i*.000137,i*.000217,i*.000097])
def store(mode):
    g.glBindRenderbuffer(g.GL_RENDERBUFFER,rb)
    g.glRenderbufferStorageMultisample(g.GL_RENDERBUFFER,count,mode,w,h)
    assert val(g.GL_RENDERBUFFER_INTERNAL_FORMAT)==mode
    g.glBindRenderbuffer(g.GL_RENDERBUFFER,0)
    assert g.glCheckFramebufferStatus(g.GL_FRAMEBUFFER)==g.GL_FRAMEBUFFER_COMPLETE
def series(mode,nposes=48,nframes=12):
    bad=[];pi=[];digests=[];hot=0
    t=time.monotonic()
    for i in range(nposes):
        move(i)
        s={}
        for j in range(nframes):
            a=render();key=digest(a)
            if key not in s:s[key]=digest(policy(a))
        if len(s)>1:bad.append(i)
        if len(set(s.values()))>1:pi.append(i)
        if i==0:
            delta=np.abs(a.astype('i')-rgb);hot=np.count_nonzero(delta)
            print('STATE',mode,'initial delta',hot,'max',delta.max(),'rgb_delta',np.count_nonzero(policy(rgb)!=policy(a)),flush=True)
        digests.append(next(iter(s)))
    move(0)
    print('OUT',mode,nposes,nframes,'bad_raw',len(bad),bad[:12],'bad_rgb',len(pi),pi[:12],'series',digest(np.array(digests)),'seconds',round(time.monotonic()-t,1),flush=True)
series('native',12,6)
for mode in (g.GL_RGBA32F,g.GL_RGBA16):
    store(mode)
    series(str(mode),64,12)
store(oldfmt)
