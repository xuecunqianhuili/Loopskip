"""R18B. The only inference change is the final ID returned to R17's dispatcher."""
from pathlib import Path
import torch

import dynamic16, dynamic17
from dynamic17 import PATHS, LOGICAL, PHYS, WEIGHT, SHA, D
from common import digest

R17 = D.parent / 'R17'
R17_PACKAGE = R17 / 'weights/router.pt'
ROUTER_SHA = '2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
MASK_123 = PATHS.index((1, 2, 3))
assert PATHS[0] == () and MASK_123 == 1


def fixed_dispatch_id(r17_ids):
    # r17_ids is 0 for rejection and 1..20 for an accepted proposal.
    # Keep both the proposal and R17 IDs intact. No host transfer here.
    return r17_ids.clamp_max(MASK_123)


class Dynamic(dynamic17.Dynamic):
    def __init__(self, package):
        package = Path(package).resolve()
        assert package == D / 'weights/router.pt'
        assert digest(package) == ROUTER_SHA == digest(R17_PACKAGE)
        # R17's constructor only admits R16/R17 paths. Use its identical F5+Router
        # initializer, requiring the exact R17 byte stream also before FREEZE.
        dynamic16.Dynamic.__init__(self, package)
        self.case = self.route = 'R18B'
        self.collection = False
        self.collect = True
        self._telemetry = None

    def heads(self, timer):
        self.same_input_ids = super().heads(timer)
        self.decision = fixed_dispatch_id(self.same_input_ids)
        return self.decision

    @torch.inference_mode()
    def predict_many(self, inputs, keys):
        # Reuse original B4 metadata and active-row receipts. R17 asserts
        # accepted ID == proposal in its receipt, replaced here after the solve.
        outputs = dynamic16.Dynamic.predict_many(self, inputs, keys)
        assert len(self.calls) in (42, 45)
        for _, meta in outputs:
            i = meta['slot']
            rec = self.routing(i)
            del rec['h']
            accept = rec['gate'] > 0
            same = rec['proposal'] if accept else 0
            assert self.ids[i] == (MASK_123 if accept else 0)
            rec.update(accepted=accept, r17_same_input=list(PATHS[same]), overridden=same != self.ids[i])
            self.receipts[i].update(rec)
            meta.update(route=self.case, **rec)
        return outputs


def with_r17(p):
    """Original, unmodified heads, solver and dispatch on the same immutable F5."""
    q = dynamic17.Dynamic.__new__(dynamic17.Dynamic)
    q.__dict__ = p.__dict__.copy()
    q.case = q.route = 'R17'
    q.active = q.force = q.timer = None
    return q


def certify(*args):
    from check18 import certify as run
    return run(*args)
