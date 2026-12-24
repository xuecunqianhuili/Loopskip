import ctypes as c,uuid,json
from mapping import ref
l=c.CDLL('libEGL.so.1');l.eglGetProcAddress.restype=c.c_void_p
def fn(name,t,*args):return c.CFUNCTYPE(t,*args)(l.eglGetProcAddress(name.encode()))
query=fn('eglQueryDevicesEXT',c.c_uint,c.c_int,c.c_void_p,c.c_void_p)
get=fn('eglQueryDeviceStringEXT',c.c_char_p,c.c_void_p,c.c_int)
binary=fn('eglQueryDeviceBinaryEXT',c.c_uint,c.c_void_p,c.c_int,c.c_int,c.c_void_p,c.c_void_p)
n=c.c_int();d=(c.c_void_p*32)()
assert query(32,d,c.byref(n))
ids={}
for i in range(n.value):
 if b'EGL_EXT_device_persistent_id' not in get(d[i],0x3055):continue
 a=(c.c_ubyte*16)();size=c.c_int()
 assert binary(d[i],0x335c,16,a,c.byref(size)) and size.value==16
 ids['GPU-'+str(uuid.UUID(bytes=bytes(a)))]=i
print(json.dumps({g:dict(v,egl=ids[v['visible']]) for g,v in ref.items()},indent=2))
