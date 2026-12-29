"""CPU-only Landlock positive/negative control. No GPU driver calls."""
from pathlib import Path
import tempfile
from runtime19 import p
from device_scope import install

root=p.HERE/'tmp'
with tempfile.TemporaryDirectory(dir=root,prefix='cpu-scope-') as tmp:
    d=Path(tmp)
    positive=d/'positive'
    negative=d/'negative'
    positive.write_text('ok')
    negative.write_text('forbidden')
    abi=install([positive])
    assert positive.read_bytes()==b'ok'
    positive.write_bytes(b'new')
    assert positive.read_bytes()==b'new'
    denied=0
    for mode in ('rb','r+b'):
        try:
            with negative.open(mode) as _:
                raise RuntimeError('unfiltered device access')
        except PermissionError:
            denied+=1
    print('CPU_ONLY, abi',abi,'two positive tests passed, denied',denied)
