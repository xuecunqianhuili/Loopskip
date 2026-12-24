"""DDP keeps full FP32 gradients. Partition only the elementwise optimizer and EMA across ranks."""

import torch
from torch import nn
import torch.distributed as dist


class ShardedAdam:
    def __init__(self, net):
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.named = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
        self.params = [p for _, p in self.named]
        size = sum(p.numel() for p in self.params)
        length = (size + self.world - 1) // self.world
        self.flat = torch.zeros(self.world * length, device=self.params[0].device, dtype=torch.float32)
        self.offset, hi = self.rank * length, (self.rank + 1) * length
        self.parts = []
        self.shape = {}
        cursor = 0
        with torch.no_grad():
            for name, p in self.named:
                assert p.is_contiguous() and p.dtype == torch.float32
                end = cursor + p.numel()
                view = self.flat[cursor:end].view_as(p)
                view.copy_(p)
                p.data = view
                self.shape[name] = (cursor, end, p.shape)
                start, finish = max(cursor, self.offset), min(end, hi)
                if finish > start:
                    self.parts.append(
                        (p, start - cursor, finish - cursor, start - self.offset, finish - self.offset)
                    )
                cursor = end
        self.leaf = nn.Parameter(self.flat[self.offset : hi])
        self.buf = torch.zeros_like(self.leaf)
        self.ema = self.leaf.detach().clone()
        self.optim = torch.optim.AdamW(
            [self.leaf], lr=3e-5, weight_decay=0.01, betas=(0.9, 0.95), eps=1e-8, fused=True
        )

    @torch.no_grad()
    def update(self, step, lr):
        self.optim.param_groups[0]["lr"] = lr
        src, dst = [], []
        for p, a, b, c, d in self.parts:
            src.append(p.grad.view(-1)[a:b])
            dst.append(self.buf[c:d])
        torch._foreach_copy_(dst, src)
        self.leaf.grad = self.buf
        self.optim.step()
        decay = min(0.999, (step - 1) / (step + 9))
        self.ema.lerp_(self.leaf, 1.0 - decay)
        # NCCL in-place all-gather with sendbuf == recvbuf + rank * count.
        dist.all_gather_into_tensor(self.flat, self.leaf.detach())

    @torch.no_grad()
    def gather(self, x):
        # Avoid a full extra GPU tensor even during serialization.
        target = torch.empty(self.flat.numel(), device="cpu", dtype=x.dtype) if not self.rank else None
        chunk = 8 * 1024**2
        for start in range(0, x.numel(), chunk):
            part = x[start : start + chunk]
            buf = torch.empty((self.world, part.numel()), device=x.device, dtype=x.dtype)
            dist.all_gather_into_tensor(buf.view(-1), part)
            if target is not None:
                target.view(self.world, -1)[:, start : start + part.numel()].copy_(buf)
            del buf
        return target

    @torch.no_grad()
    def state(self, net, final=False):
        ema = self.gather(self.ema)
        moment = {}
        if not final:
            state = self.optim.state[self.leaf]
            for key in ("exp_avg", "exp_avg_sq"):
                moment[key] = self.gather(state[key])
            moment["step"] = state["step"].cpu()
            moment["layout"] = self.shape
            moment["world_size"] = self.world
            moment["hyperparameters"] = {k: v for k, v in self.optim.param_groups[0].items() if k != "params"}
        if self.rank != 0:
            return None, None
        shadow = {n: ema[a:b].view(shape) for n, (a, b, shape) in self.shape.items()}
        shadow.update({n: p.detach().cpu() for n, p in net.named_parameters() if not p.requires_grad})
        assert set(shadow) == set(net.state_dict())
        return shadow, moment
