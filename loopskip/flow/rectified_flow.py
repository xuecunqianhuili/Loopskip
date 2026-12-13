import torch
from loopskip.models.depth_router import router_features


def flow_pair(actions, t=None, noise=None):
    t = torch.rand(actions.shape[0], device=actions.device) if t is None else t
    noise = torch.randn_like(actions) if noise is None else noise
    return (1 - t[:, None, None]) * noise + t[:, None, None] * actions, actions - noise, t


@torch.inference_mode()
def sample(model, obs, steps=4, gear=6, router=None, oracle=None, noise=None, compiled=None, record=True, generator=None):
    if steps < 1:
        raise ValueError("steps must be positive")
    b = obs["proprio"].shape[0]
    if (router is not None or oracle is not None) and b != 1:
        raise ValueError("Dynamic sequence routing is batch=1; use separate rollout workers")
    if router is not None and oracle is not None:
        raise ValueError("Choose router or oracle, not both")
    x = torch.randn((b, model.cfg.horizon, model.cfg.action_dim), device=obs["proprio"].device,
                    generator=generator) if noise is None else noise.clone()
    encoded = model.encoder(obs)
    trace = []
    one_d_features = router_features(model, obs, x, x.new_zeros(b), "1d", encoded=encoded) if router is not None and router.mode == "1d" else None
    for k in range(steps):
        t = x.new_full((b,), k / steps)
        h, c = model.prepare(x, t, obs, encoded)
        chosen = gear
        if router is not None:
            features = one_d_features if one_d_features is not None else h.mean(1)
            # Real CPU/GPU synchronization; included in end-to-end latency.
            chosen = int(router(features, obs["proprio"], t).argmax(-1).item())
        if oracle is not None:
            velocity, chosen = oracle(model, h, c, t)
        else:
            velocity = model.forward_core_and_coda(h, c, chosen) if compiled is None else compiled[chosen](h, c)
        x = x + velocity / steps
        if record:
            trace.append({"flow_step": k, "flow_time": k / steps, "gear": chosen, "depth": model.depths[chosen]})
    return x, trace
