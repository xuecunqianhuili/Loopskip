from devices import matrix,R,c,import_rendering
import json,os,uuid,torch
from mapping import ref
stats=matrix()
g=stats['physical']
assert stats['torch']=='2.11.0+cu128'
uid=str(torch.cuda.get_device_properties(0).uuid)
assert 'GPU-'+uid==stats['visible']==ref[g]['visible'] and ref[g]['pci']==stats['pci']
import_rendering()
from robosuite.renderers.context.egl_context import EGLGLContext
from OpenGL import GL
gl=EGLGLContext(256,256)
gl.make_current()
lib=c.CDLL('libEGL.so.1');lib.eglGetProcAddress.restype=c.c_void_p
fn=c.CFUNCTYPE(None,c.c_int,c.c_void_p)(lib.eglGetProcAddress(b'glGetUnsignedBytevEXT'))
arr=(c.c_ubyte*16)();fn(0x9597,arr)
stats.update(gl_uuid=str(uuid.UUID(bytes=bytes(arr))),gl=GL.glGetString(GL.GL_RENDERER).decode(),
             egl=int(os.environ['MUJOCO_EGL_DEVICE_ID']),cuda_uuid=uid,cuda_evidence=f'logs/reboot_{g}.log')
assert stats['gl_uuid']==uid and 'A800' in stats['gl']
gl.free()
with (R/f'raw/reboot_{g}.json').open('x') as f: json.dump(stats,f,indent=2)
print(stats)
