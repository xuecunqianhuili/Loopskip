"""8-GPU equivalence of partitioned fused AdamW, EMA, moments and checkpoint gathering."""

import os
import torch
from torch import distributed as dist, nn
from devices import require
from common import OUT, save
from sharded_adam import ShardedAdam
from copy import deepcopy


def run():
    i = int(os.environ["LOCAL_RANK"])
    require(i, i)
    device = torch.device("cuda", i)
    dist.init_process_group("nccl", device_id=device)
    torch.manual_seed(42)
    net = nn.Sequential(nn.Linear(512, 511), nn.SiLU(), nn.Linear(511, 3)).to(device)
    net[2].bias.requires_grad_(False)
    ref = deepcopy(net)
    reference = [p for p in ref.parameters() if p.requires_grad]
    ema = [p.detach().clone() for p in reference]
    full = torch.optim.AdamW(reference, lr=3e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, fused=True)
    sh = ShardedAdam(net)
    ddp = nn.parallel.DistributedDataParallel(
        net, device_ids=[i], gradient_as_bucket_view=True, find_unused_parameters=False
    )
    maxerr = 0
    for step in range(1, 6):
        x = torch.randn((10, 512), device=device)
        y = ddp(x)
        y.square().sum().backward()
        for p, q in zip(sh.params, reference):
            q.grad = p.grad.detach().clone()
        full.step()
        torch._foreach_lerp_(ema, [p.detach() for p in reference], 1 - (step - 1) / (step + 9))
        sh.update(step, 3e-5)
        ddp.zero_grad(set_to_none=False)
        maxerr = max(maxerr, max((p - q).abs().max().item() for p, q in zip(sh.params, reference)))
    shadow, opt = sh.state(net)
    assert maxerr == 0, maxerr
    if i == 0:
        for (n, p), value, q in zip(sh.named, ema, reference):
            assert torch.equal(shadow[n], value.cpu())
            for key in ("exp_avg", "exp_avg_sq"):
                a, b, shape = sh.shape[n]
                assert torch.equal(opt[key][a:b].view(shape), full.state[q][key].cpu())
        save(
            OUT / "checks/adam_equivalence.json",
            dict(
                status="PASS",
                world=dist.get_world_size(),
                steps=5,
                max_parameter_error=maxerr,
                ema_error=0,
                moment_error=0,
            ),
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    run()
