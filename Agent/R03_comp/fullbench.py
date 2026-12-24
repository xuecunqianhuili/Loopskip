from loopskip.wam.harness import WAMBenchmark
from pathlib import Path
from devices import R,c
import json,os,uuid,time
class ResumeBenchmark(WAMBenchmark):
    last=-1
    def reset(self,task):
        # On a restart replay the ordered hard resets and settling only. Prior
        # task actions are never re-evaluated, and only claimed episodes submit.
        ep=task['episode_idx']
        assert ep>self.last
        for skipped in range(self.last+1,ep):
            super().reset({**task,'episode_idx':skipped})
        obs=super().reset(task)
        if self.last<0:
            lib=c.CDLL('libEGL.so.1');lib.eglGetProcAddress.restype=c.c_void_p
            fn=c.CFUNCTYPE(None,c.c_int,c.c_void_p)(lib.eglGetProcAddress(b'glGetUnsignedBytevEXT'))
            arr=(c.c_ubyte*16)();fn(0x9597,arr)
            uid=str(uuid.UUID(bytes=bytes(arr)))
            ref=json.loads((R/'raw'/('smoke_'+os.environ['R03_GPU']+'.json')).read_text())
            assert uid==ref['cuda_uuid'] and ref['physical']==int(os.environ['R03_GPU'])
            print('render check',os.getpid(),uid,self.initial_hash,flush=True)
        self.last=ep
        return obs
