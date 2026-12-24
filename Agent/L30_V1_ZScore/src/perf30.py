"""Runtime observations only. The hooks are removed before backward."""

from collections import defaultdict
from common import save


class Trace:
    def __init__(self, model, runner):
        self.hooks = []
        self.sizes = defaultdict(list)
        self.sync = []
        self.net = model
        self.net.trace = dict(video=[], action=[])
        for i, blk in enumerate(model.video.blocks):
            for name in ("k", "v"):

                def proj(m, x, out, label=f"v{i + 1}_{name}"):
                    self.sizes[label].append([len(out), str(out.dtype)])

                self.hooks.append(getattr(blk.self_attn, name).register_forward_hook(proj))
        for i, blk in enumerate(model.action.blocks):

            def action(m, x, out, label=f"a{i + 1}"):
                self.sizes[label].append([len(out), int(out.shape[1]), str(out.dtype)])

            self.hooks.append(blk.self_attn.q.register_forward_hook(action))
        self.ddp = runner
        assert runner.gradient_as_bucket_view and not runner.find_unused_parameters
        self.caps = runner._get_ddp_logging_data().get("bucket_cap_bytes")

    def finish_micro(self, b, k):
        self.sync.append(self.ddp.require_backward_grad_sync)
        if k:
            return
        for h in self.hooks:
            h.remove()
        tr = self.net.trace
        self.net.trace = None
        n = len(b["action"])
        self.n = n
        assert [r[0] for r in tr["video"]] == list(range(30))
        for i in range(30):
            for name in ("k", "v"):
                assert self.sizes[f"v{i + 1}_{name}"] == [[n, "torch.bfloat16"]]
            q = self.sizes[f"a{i + 1}"]
            repeat = 2 if self.net.loop is not None and 10 <= i < 20 else 1
            mult = 2 if self.net.loop is not None and i >= 20 else 1
            assert q == [[n * mult, 32, "torch.bfloat16"]] * repeat
        for i, r, key, value, rot, t, c in tr["action"]:
            assert (i, key, value) == tr["video"][i]
        assert len({(x[4], x[5]) for x in tr["action"]}) == 1

    def record(self, path, accum):
        assert self.sync == [False] * (accum - 1) + [True]
        save(
            path,
            dict(
                model=self.net.name,
                micro=self.n,
                accum=accum,
                find_unused_parameters=self.ddp.find_unused_parameters,
                gradient_as_bucket_view=self.ddp.gradient_as_bucket_view,
                bucket_cap_bytes=self.caps,
                require_backward_grad_sync=self.sync,
                visual_sweeps=1,
                shared_kv=True,
                token_count=32,
                packed=bool(self.net.loop and self.net.pack),
                all_shapes=dict(self.sizes),
                recompute=self.net.recompute,
                amp="bf16",
                status="PASS",
            ),
        )
