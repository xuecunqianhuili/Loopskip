import os
from adapter.harness import WAMBenchmark
from devices import gl_uuid, MAP


class ResumeBenchmark(WAMBenchmark):
    last = -1

    def reset(self, task):
        i = task["episode_idx"]
        assert self.last < i < 50
        for skipped in range(self.last + 1, i):
            super().reset(dict(task, episode_idx=skipped))
        obs = super().reset(task)
        if self.last < 0:
            assert gl_uuid() == MAP[int(os.environ["R08_GPU"])]["visible"]
        self.last = i
        return obs
