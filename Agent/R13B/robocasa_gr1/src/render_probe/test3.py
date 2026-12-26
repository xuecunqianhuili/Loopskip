active=con.texture[3]
g.glBindTexture(target,active)
g.glPixelStorei(g.GL_PACK_ALIGNMENT,1)
g.glPixelStorei(g.GL_UNPACK_ALIGNMENT,1)
levels=[]
for p in range(11):
    n=g.glGetTexLevelParameteriv(target,p,g.GL_TEXTURE_WIDTH)
    levels.append((n,g.glGetTexImage(target,p,g.GL_RGB,g.GL_UNSIGNED_BYTE)))
g.glBindTexture(target,0)
for key,values in [(0x84fe,(1.1,2,1)),(g.GL_TEXTURE_LOD_BIAS,(1/256,-1/256,0))]:
    for val in values:
        g.glBindTexture(target,active)
        g.glTexParameterf(target,key,val)
        g.glBindTexture(target,0)
        sample(str(key)+'_'+str(val),28)
def upload(fmt):
    g.glBindTexture(target,active)
    for j,(n,b) in enumerate(levels):
        g.glTexImage2D(target,j,fmt,n,n,0,g.GL_RGB,g.GL_UNSIGNED_BYTE,b)
        assert bytes(g.glGetTexImage(target,j,g.GL_RGB,g.GL_UNSIGNED_BYTE))==bytes(b)
    g.glBindTexture(target,0)
for fmt in (g.GL_RGB8,g.GL_RGBA8,g.GL_RGB16,g.GL_RGB16F,g.GL_RGB32F,g.GL_RGB):
    upload(fmt)
    sample(str(fmt),44)
# Force explicit lod precision boundaries at the natural range
for key,val in ((g.GL_TEXTURE_MAX_LEVEL,10),(g.GL_TEXTURE_MAX_LOD,10),(g.GL_TEXTURE_MIN_LOD,0)):
    g.glBindTexture(target,active)
    g.glTexParameteri(target,key,val)
    g.glBindTexture(target,0)
    sample(str(key),40)

