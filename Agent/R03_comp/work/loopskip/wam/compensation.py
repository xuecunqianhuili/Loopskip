"""Two-step, path-conditioned correction at the single shared action readout."""
import torch
from torch import nn

class Adapter(nn.Module):
    def __init__(self, scale=1.):
        super().__init__()
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.norm = nn.LayerNorm(512, elementwise_affine=False)
        self.first, self.second = nn.Embedding(7, 8), nn.Embedding(7, 8)
        self.net = nn.Sequential(nn.Linear(528, 64), nn.SiLU(), nn.Linear(64, 512))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h, paths):
        a, b = paths.unbind(-1)
        emb = torch.cat([self.first(a), self.second(b)], dim=-1)
        x = torch.cat([self.norm(h.float()), emb[:,None].expand(-1,h.size(1),-1)], dim=-1)
        return h + (self.scale * self.net(x).float()).to(h.dtype)

def attach(policy, path):
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    assert bundle['identity']==policy.identity and bundle['epoch']==12
    assert (policy.action_horizon, policy.exec_prefix, policy.steps)==(32,10,2)
    assert policy.router.family=='joint' and policy.mode=='router' and policy.video_mode=='auto'
    module=Adapter()
    module.load_state_dict(bundle['state_dict'],strict=True)
    policy.adapter=module.to(policy.device).requires_grad_(False).eval()

class Correction:
    def __init__(self, adapter, mode, batch):
        self.adapter, self.mode = adapter, mode
        self.rows = [None] * batch

    def bind(self, first):
        self.first = first
        if self.adapter is not None and self.mode == "full30":
            return self

    def __call__(self, ids, gear, h):
        if gear==6:
            return h
        assert h.shape[1:]==(32,512) and len(h)==len(ids)
        # Keep only one invocation per actual second-step group. CPU ids are
        # already available from the Joint router. Never execute another tail.
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        paths = torch.tensor([(self.first[i],gear) for i in ids],device=h.device)
        base = h[:,:10]
        updated = self.adapter(base,paths)
        result = torch.cat((updated,h[:,10:]),dim=1)
        end.record()
        # Diagnostics after the measured operator, before the existing host copy.
        levels = torch.stack((base.float(),updated.float()-base.float())).square().mean((-2,-1)).sqrt()
        for j, i in enumerate(ids):
            self.rows[i] = (start,end,levels[:,j],len(ids))
        return result

    @staticmethod
    def stats(row):
        if row is None:
            return dict(active=False,cuda_ms=0.,hidden_rms=0.,residual_rms=0.,relative_rms=0.,group_size=0)
        start,end,levels,n=row
        h,d=levels.tolist()
        return dict(active=True,cuda_ms=start.elapsed_time(end),hidden_rms=h,residual_rms=d,
                    relative_rms=d/max(h,1e-12),group_size=n)
