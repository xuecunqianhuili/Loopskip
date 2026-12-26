"""Exercise the pinned Rank's host-launch branch on CPU with a recording CUDA ABI.
Does not substitute for graph execution. No test object is imported by production.
"""
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import ctypes as c
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from fastpath import HostRank, driver

assert not torch.cuda.is_available()
events = []
class Stream:
    cuda_stream = 99
    def synchronize(self):
        events.append("sync")

class Graph:
    def __init__(self, *, keep_graph):
        assert keep_graph
    def capture_begin(self, *, pool):
        assert pool == (8, 2)
        events.append("capture_begin")
    def capture_end(self):
        events.append("capture_end")
    def raw_cuda_graph(self):
        return 100

class API:
    def cudaGraphInstantiateWithFlags(self, out, graph, flags):
        assert graph.value == 100 and flags.value == 0
        c.cast(out, c.POINTER(c.c_void_p))[0] = 101
        events.append("instantiate")
        return 0
    def cudaGraphUpload(self, graph, stream):
        assert graph.value == 101 and stream.value == 99
        events.append("upload")
        return 0
    def cudaGraphLaunch(self, graph, stream):
        assert graph.value == 101 and stream.value == 99
        events.append("launch")
        return 0
    def cudaGraphExecDestroy(self, graph):
        assert graph.value == 101
        events.append("destroy")
        return 0

with patch.object(torch.cuda, "CUDAGraph", Graph), patch.object(torch.cuda, "stream", lambda s:nullcontext()), \
        patch.object(torch.cuda, "device", lambda i:nullcontext()):
    rank = HostRank.__new__(HostRank)
    rank.device, rank.stream, rank.rt = 0, Stream(), API()
    rank.state = torch.zeros(1, dtype=torch.int32)
    rank.handle, rank.pool, rank.graphs, rank.capturing = driver.Ptr(99), (8,2), {}, False
    rank.capture("C", lambda:events.append("record" if rank.capturing else "warm"),
                 width=None, stream=rank.stream)
    rank.launch("C")
    rank.launch("C")
    rank.release("C")
    assert not rank.graphs
assert [e for e in events if e != "sync"] == [
    "warm", "capture_begin", "record", "capture_end", "instantiate", "upload", "launch", "launch", "destroy"]
print("PASS UltraFast Rank host dispatch, recorded ABI, CPU only", events)
