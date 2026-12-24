import ctypes as c,sys,os,json,pathlib,time
from pathlib import Path
R=Path(__file__).resolve().parent
def egl_map():
    l=c.CDLL('libEGL.so.1');l.eglGetProcAddress.restype=c.c_void_p
    def fn(name,t,*args):return c.CFUNCTYPE(t,*args)(l.eglGetProcAddress(name.encode()))
    query=fn('eglQueryDevicesEXT',c.c_uint,c.c_int,c.c_void_p,c.c_void_p)
    get=fn('eglQueryDeviceStringEXT',c.c_char_p,c.c_void_p,c.c_int)
    n=c.c_int();d=(c.c_void_p*32)()
    assert query(32,d,c.byref(n))
    result={}
    for i in range(n.value):
        sd={}
        for v in (0x3233,0x3377):
            path=get(d[i],v)
            if path:
                k=Path(path.decode()).name; link=(Path('/sys/class/drm')/k/'device').resolve().name
                sd[k]=link
        result[i]=sd
    print(json.dumps(result,indent=2))
    return result
def cuda_pci():
    lib=c.CDLL('libcuda.so.1');r=lib.cuInit(0);assert r==0,r
    dev=c.c_int();rc=lib.cuDeviceGet(c.byref(dev),0)
    if rc:print('cuDeviceGet error',rc);sys.exit(77)
    id=c.create_string_buffer(32)
    assert lib.cuDeviceGetPCIBusId(id,32,dev)==0
    return id.value.decode().lower()
def physical(pci):
    text=(Path('/proc/driver/nvidia/gpus')/pci/'information').read_text()
    return int(text.split('Device Minor:')[1].split()[0])
def matrix():
    pci=cuda_pci();minor=physical(pci)
    print('PCI',pci,'server',minor,'visible',os.environ['CUDA_VISIBLE_DEVICES'],flush=True)
    if minor not in (0,1,2,4,5,6) or minor!=int(os.environ['R03_GPU']):print('excluded, no context or allocation');sys.exit(76)
    import torch
    torch.cuda.set_device(0)
    x=torch.ones((128,128),device='cuda:0',dtype=torch.bfloat16)
    y=x@x
    torch.cuda.synchronize(0)
    assert y[0,0].item()==128
    print(torch.cuda.get_device_name(0),torch.cuda.mem_get_info(0),flush=True)
    print(torch.cuda.get_device_properties(0))
    return dict(physical=minor,pci=pci,visible=os.environ['CUDA_VISIBLE_DEVICES'],memory=list(torch.cuda.mem_get_info(0)),torch=torch.__version__)
if __name__=='__main__':
    if sys.argv[1]=='egl':egl_map()
    else:
        stats=matrix()
        (R/'raw'/('gpu_'+sys.argv[1]+'.json')).write_text(json.dumps(stats))

def import_rendering():
    # robosuite's import-only ordinal substring assertion does not support UUIDs.
    # Keep CUDA visibility untouched. Set the EGL ordinal before creating any context.
    if not os.getenv("R03_GPU"):
        return
    from mapping import ref
    d=ref[int(os.environ["R03_GPU"])]
    assert os.environ["CUDA_VISIBLE_DEVICES"]==d["visible"]
    assert os.environ["MUJOCO_EGL_DEVICE_ID"]==str(d["egl"])
    egl=os.environ.pop("MUJOCO_EGL_DEVICE_ID")
    try:
        import robosuite.utils.binding_utils
    finally:
        os.environ["MUJOCO_EGL_DEVICE_ID"]=egl
