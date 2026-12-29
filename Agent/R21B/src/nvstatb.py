"""Read-only A800 telemetry through the local NVML ABI. No CUDA contexts."""
import ctypes as c
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

_MIB = 1024**2
_UINT = c.c_uint
_DEVICE = c.c_void_p
_NVML = c.CDLL('libnvidia-ml.so.1')


class _Memory(c.Structure):
    _fields_ = [('total', c.c_uint64), ('free', c.c_uint64), ('used', c.c_uint64)]


class _Usage(c.Structure):
    _fields_ = [('gpu', _UINT), ('memory', _UINT)]


class _Process(c.Structure):
    # Unversioned *RunningProcesses uses nvmlProcessInfo_v1_t (nvml.h).
    _fields_ = [('pid', _UINT), ('usedGpuMemory', c.c_uint64)]


def _bind(symbol, *args):
    fn = getattr(_NVML, 'nvml'+symbol)
    fn.argtypes = args
    fn.restype = c.c_int
    return fn


_init = _bind('Init_v2')
_shutdown = _bind('Shutdown')
_error = _bind('ErrorString', c.c_int)
_error.restype = c.c_char_p
_count = _bind('DeviceGetCount_v2', c.POINTER(_UINT))
_handle = _bind('DeviceGetHandleByIndex_v2', _UINT, c.POINTER(_DEVICE))
_uuid = _bind('DeviceGetUUID', _DEVICE, c.POINTER(c.c_char), _UINT)
_minor = _bind('DeviceGetMinorNumber', _DEVICE, c.POINTER(_UINT))
_memory = _bind('DeviceGetMemoryInfo', _DEVICE, c.POINTER(_Memory))
_temp = _bind('DeviceGetTemperature', _DEVICE, _UINT, c.POINTER(_UINT))
_util = _bind('DeviceGetUtilizationRates', _DEVICE, c.POINTER(_Usage))
_processes = tuple(_bind(f'DeviceGet{kind}RunningProcesses', _DEVICE, c.POINTER(_UINT),
                         c.POINTER(_Process)) for kind in ('Compute', 'Graphics'))


def _ok(fn, *args):
    rc = fn(*args)
    if rc:
        raise RuntimeError(f'{fn.__name__} failed ({rc}) {_error(rc)!r}')


def _pids(device, fn):
    capacity = 64
    for _ in range(6):
        items = (_Process*capacity)()
        n = _UINT(capacity)
        rc = fn(device, c.byref(n), items)
        if rc == 7:  # NVML_ERROR_INSUFFICIENT_SIZE, including process churn.
            capacity = max(2*capacity, n.value+16)
            continue
        if rc or n.value > capacity:
            raise RuntimeError(f'{fn.__name__} failed ({rc}) {_error(rc)!r}')
        for row in items[:n.value]:
            if not row.pid or row.usedGpuMemory == (1<<64)-1:
                raise RuntimeError('NVML could not attribute process memory')
            yield int(row.pid), row.usedGpuMemory//_MIB
        return
    raise RuntimeError(f'{fn.__name__} process list kept growing')


def _physical():
    devices = {}
    for path in Path('/proc/driver/nvidia/gpus').glob('*/information'):
        fields = dict(tuple(s.strip() for s in line.split(':', 1))
                      for line in path.read_text().splitlines() if ':' in line)
        devices[int(fields['Device Minor'])] = fields['GPU UUID']
    if set(devices) != set(range(8)) or len(set(devices.values())) != 8:
        raise RuntimeError('Incomplete physical device map')
    return devices


def _one(i, expected):
    device, minor = _DEVICE(), _UINT()
    name = c.create_string_buffer(96)
    _ok(_handle,i,c.byref(device))
    _ok(_minor,device,c.byref(minor))
    _ok(_uuid,device,name,len(name))
    uuid = name.value.decode('ascii')
    if minor.value != i or expected[i] != uuid or not uuid.startswith('GPU-'):
        raise RuntimeError(f'GPU mapping mismatch at {i}: {uuid} vs {expected[i]}')
    mem = {}
    for fn in _processes:
        for pid, size in _pids(device, fn):
            # Hybrid C+G clients occur in both lists with total process memory.
            mem[pid] = max(size, mem.get(pid, 0))
    usage, temp, memory = _Usage(), _UINT(), _Memory()
    _ok(_util,device,c.byref(usage))
    _ok(_temp,device,0,c.byref(temp))
    _ok(_memory,device,c.byref(memory))
    if usage.gpu > 100 or not memory.total or memory.free > memory.total:
        raise RuntimeError(f'Invalid NVML values for GPU {i}')
    return i,dict(uuid=uuid,free=memory.free//_MIB,temp=temp.value,util=usage.gpu,mem=mem)


def sample():
    """Return a complete physical-index snapshot or raise on missing telemetry."""
    expected = _physical()
    _ok(_init)
    try:
        n = _UINT()
        _ok(_count, c.byref(n))
        if n.value != len(expected):
            raise RuntimeError(f'NVML reports {n.value} devices, expected {len(expected)}')
        # NVML is thread-safe. Bound skew across cards without starting child processes.
        with ThreadPoolExecutor(max_workers=n.value) as pool:
            return dict(pool.map(lambda i: _one(i,expected),range(n.value)))
    finally:
        _ok(_shutdown)
