import torch
from common import OUT, SEED, SIZE, PER_EPOCH, save
from data30 import Frames
from train30 import shards, Batches
from loopedwam.data.plans import elastic_batches
import hashlib


def run():
    verified = {}
    for n in range(1, 9):
        layout = shards(n, 10)
        jobs = [iter(Batches(i, layout, PER_EPOCH)) for i in range(n)]
        h = hashlib.sha256()
        steps = 0
        for ref in elastic_batches(SIZE, 128, 1, 0, SEED, 0):
            new = [k for job, sizes in zip(jobs, layout) for block in sizes for k in next(job)[1]]
            assert ref == new
            h.update(str(new).encode())
            steps += 1
        assert steps == PER_EPOCH
        verified[n] = dict(
            steps=steps, layout=layout, sha=h.hexdigest(), last_batch_valid=sum(v != -1 for v in new)
        )
    assert len({v["sha"] for v in verified.values()}) == 1
    ds = Frames()
    sample = Batches(0, shards(8, 10), 5)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=None,
        sampler=sample,
        num_workers=2,
        multiprocessing_context="forkserver",
        prefetch_factor=3,
        persistent_workers=True,
    )
    for item, batch in zip(sample, loader, strict=True):
        expected = ds[item]
        assert all(torch.equal(v, expected[k]) for k, v in batch.items())
    save(OUT / "checks/sampler_test.json", verified)
    print("All world sizes, rank 0 multiprocess loader verified", verified[8])


if __name__ == "__main__":
    run()
