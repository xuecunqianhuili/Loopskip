"""Check actual EGL UUID from a pinned robosuite context."""
import ctypes as c, uuid, os
from resources import OUT, atomic, now, gpus
from gr1_sim import _client

i = int(os.environ['R13_GPU'])
gpu = next(g for g in gpus() if g['id']==i)
if gpu['protected'] or gpu['free_MiB']<1024 or gpu['uuid']!=os.environ['CUDA_VISIBLE_DEVICES']:
    raise RuntimeError(gpu)
_client()
from robosuite.renderers.context.egl_context import EGLGLContext
ctx = EGLGLContext(256,256)
try:
    ctx.make_current()
    lib = c.CDLL('libEGL.so.1')
    lib.eglGetProcAddress.restype = c.c_void_p
    fn = c.CFUNCTYPE(None,c.c_int,c.c_void_p)(lib.eglGetProcAddress(b'glGetUnsignedBytevEXT'))
    data=(c.c_ubyte*16)()
    fn(0x9597,data)
    actual = 'GPU-'+str(uuid.UUID(bytes=bytes(data)))
    if actual != gpu['uuid']: raise RuntimeError((actual,gpu))
    print('verified EGL',actual,flush=True)
    atomic(OUT/'checks'/f'gr1_egl_{i}.json', dict(before=gpu,actual=actual,device=i,egl=os.environ['MUJOCO_EGL_DEVICE_ID'],beijing=now()))
finally:
    ctx.free()
