"""Restrict this child to one GPU with an unprivileged, process-local Landlock ruleset."""
import ctypes as c
import json
import os
from pathlib import Path
import re
import sys

# /usr/include/linux/landlock.h and the host's x86_64 unistd_64.h.
CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444,445,446
PR_SET_NO_NEW_PRIVS = 38
ACCESS_READ_WRITE=(1<<2)|(1<<1)


class Beneath(c.Structure):
    _pack_=1
    _fields_=[('allowed_access',c.c_uint64),('parent_fd',c.c_int32)]


def install(allowed):
    if os.uname().machine!='x86_64' or not sys.platform.startswith('linux'):
        raise RuntimeError('Linux x86_64 required')
    libc=c.CDLL(None,use_errno=True)
    libc.syscall.restype=c.c_long
    def ok(value):
        if value<0:
            n=c.get_errno()
            raise OSError(n,os.strerror(n))
        return value
    abi=ok(libc.syscall(CREATE_RULESET,None,0,1))
    flags=c.c_uint64(ACCESS_READ_WRITE)
    rules=ok(libc.syscall(CREATE_RULESET,c.byref(flags),c.sizeof(flags),0))
    try:
        for entry in allowed:
            fd=os.open(entry,os.O_PATH|os.O_CLOEXEC)
            try:
                rule=Beneath(ACCESS_READ_WRITE,fd)
                ok(libc.syscall(ADD_RULE,rules,1,c.byref(rule),0))
            finally:
                os.close(fd)
        ok(libc.prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0))
        ok(libc.syscall(RESTRICT_SELF,rules,0))
    finally:
        os.close(rules)
    return abi


def restrict(device):
    # The application retains its ordinary access outside /dev. Existing filesystem
    # permissions and the simulator's audit hook continue to apply.
    allowed=[path for path in Path('/').iterdir() if path.name!='dev' and not path.is_symlink()]
    i=device['id']
    gpu=Path('/dev')/f'nvidia{i}'
    if not gpu.is_char_device() or os.minor(gpu.stat().st_rdev)!=i:
        raise RuntimeError('unexpected NVIDIA minor number')
    drm=[Path('/dev/dri/by-path')/('pci-'+device['pci']+'-'+kind) for kind in ('card','render')]
    if not all(f.resolve().parent==Path('/dev/dri') and f.is_char_device() for f in drm):
        raise RuntimeError('missing verified PCI graphics node')
    allowed.extend([gpu,*drm])
    for f in Path('/dev').iterdir():
        if f.is_symlink() or re.fullmatch('nvidia[0-9]+',f.name) or f.name=='dri':
            continue
        if f.name in ('null','zero','full','tty','shm','pts','random','urandom','nvidiactl') or f.name.startswith('nvidia-'):
            allowed.append(f)
    abi=install(allowed)
    print('DEVICE_ALLOWLIST',json.dumps(dict(abi=abi,gpu=str(gpu),uuid=device['uuid'],
                                             drm=[str(f.resolve()) for f in drm])),flush=True)
