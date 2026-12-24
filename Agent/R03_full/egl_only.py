"""Complete only the GL side when the CUDA matrix probe ran but a combined probe timed out."""
import ast,os,json,re,uuid
from devices import R,c,import_rendering
from mapping import ref
g=int(os.environ['R03_GPU'])
log=(R/f'logs/probe_{g}.log').read_text()
stats=ast.literal_eval(next(x.split(' matrix ',1)[1] for x in log.splitlines() if ' matrix {' in x))
uid=re.search(r'uuid=([\da-f-]+),',log)[1]
assert stats['physical']==g and 'GPU-'+uid==stats['visible']==os.environ['CUDA_VISIBLE_DEVICES']==ref[g]['visible']
assert stats['pci']==ref[g]['pci'] and stats['torch']=='2.11.0+cu128'
import_rendering()
from robosuite.renderers.context.egl_context import EGLGLContext
from OpenGL import GL
gl=EGLGLContext(256,256)
gl.make_current()
lib=c.CDLL('libEGL.so.1');lib.eglGetProcAddress.restype=c.c_void_p
fn=c.CFUNCTYPE(None,c.c_int,c.c_void_p)(lib.eglGetProcAddress(b'glGetUnsignedBytevEXT'))
arr=(c.c_ubyte*16)();fn(0x9597,arr)
stats.update(gl_uuid=str(uuid.UUID(bytes=bytes(arr))),gl=GL.glGetString(GL.GL_RENDERER).decode(),
             egl=int(os.environ['MUJOCO_EGL_DEVICE_ID']),cuda_uuid=uid,cuda_evidence=f'logs/probe_{g}.log')
assert stats['gl_uuid']==uid and 'A800' in stats['gl']
gl.free()
with (R/f'raw/smoke_{g}.json').open('x') as f: json.dump(stats,f,indent=2)
print(stats)
