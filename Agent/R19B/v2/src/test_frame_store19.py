"""CPU-only byte checks for the GR1 frozen visual cache."""
import os
import unittest
import tempfile
from pathlib import Path
from collections import Counter
import numpy as np
from frame_store19 import Store,assemble,SHAPE

class TestFrames(unittest.TestCase):
    def test_all_patterns(self):
        class Fixture:
            def __init__(self,mask):
                self.mask=mask
                self.metrics=Counter()
            def get(self,i,p):
                if self.mask&(1<<i):return expected[i]
            def put(self,i,p,v):assert expected[i].tobytes()==v.tobytes()
        inp=np.zeros((19,256,256,3),np.uint8)
        inp[:,0,0,0]=np.arange(len(inp))
        def native(a):
            return np.broadcast_to(a[:,0,0,0].astype(np.float32).reshape(-1,1,1,1,1),(len(a),*SHAPE))
        expected=native(inp)
        for size in (3,4,5,8,14,15,16,19):
            for pattern in (0,1,7,8,13,32,127,1012,0xAAAA,0xFFF0,0xFFFF):
                result=assemble(native,inp[:size],list(range(size)),Fixture(pattern))
                assert result.tobytes()==expected[:size].tobytes()

    def test_lossless(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=Store(Path(tmp).resolve(),'ff'*32,100,reserve=0)
            s.begin()
            x=b'x'*32
            y=np.zeros(SHAPE,dtype=np.float32)
            y[0]=-0.
            y[1]=0.125
            s.put(1,x,y)
            assert s.get(1,x).tobytes()==y.tobytes()
            with self.assertRaises(ValueError):s.get(1,b'y'*32)
            with self.assertRaises(ValueError):s.put(1,x,np.ones_like(y))
            fd,off=s.slot(1)
            os.pwrite(fd,b'\xff',off+71)
            assert s.get(1,x) is None
            s.put(1,x,y)
            assert s.get(1,x).tobytes()==y.tobytes()
            y[2]=0.0001
            s.put(2,x,y)
            assert s.get(2,x) is None
            s.close()

if __name__=='__main__':unittest.main()
