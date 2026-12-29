"""CPU-only check of environment, PCI and private launch wiring. No driver or simulator."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os
import tempfile
import runtime19 as adapter
from runtime19 import p


def test():
    evidence=p.signed(p.HERE/'binding/approved.json')
    assert p.sha(p.HERE/'runtime19.py')==evidence['runtime_sha256']
    assert evidence['scope']==p.reference(p.HERE/'device_scope.py')
    seen=[]
    for dev in p.raw(p.A/'checks/devices.json'):
        with tempfile.TemporaryDirectory(dir=p.HERE/'tmp') as tmp,ExitStack() as context:
            root=Path(tmp)
            (root/'checks').mkdir()
            (root/'checks/devices.json').write_bytes(p.canonical([dev]))
            context.enter_context(patch.dict(os.environ,CUDA_VISIBLE_DEVICES=dev['uuid'],R13_GPU=str(dev['id'])))
            context.enter_context(patch.object(adapter.sys,'addaudithook',lambda audit: None))
            context.enter_context(patch.object(adapter,'_module',return_value=SimpleNamespace(restrict=seen.append)))
            adapter.protect(root)
            assert seen[-1]==dev
            with patch.dict(os.environ,CUDA_VISIBLE_DEVICES='forbidden'):
                try:
                    adapter.protect(root)
                except ValueError:
                    pass
                else:
                    raise AssertionError('accepted changed renderer UUID')
    assert len(seen)==8
    print('CPU_ONLY metadata for 8 devices matched, 8 incorrect UUIDs rejected')


if __name__=='__main__':
    test()
