"""Scoped offscreen rendering optimizations for a single LIBERO simulator process."""

from contextlib import contextmanager
from functools import wraps
from hashlib import blake2b
from unittest.mock import patch


def asset_signature(model):
    """Hash compiled texture/mesh content and frame buffer settings, excluding poses."""
    digest = blake2b(digest_size=20)
    for name in sorted(dir(model)):
        if name.startswith(("mesh_", "tex_", "skin_", "hfield_")):
            value = getattr(model, name)
            if hasattr(value, "tobytes"):
                digest.update(name.encode())
                digest.update(value.tobytes())
    vis = model.vis
    digest.update(
        str(
            (
                vis.global_.offwidth,
                vis.global_.offheight,
                vis.quality.offsamples,
                vis.quality.shadowsize,
                vis.quality.numslices,
                vis.quality.numstacks,
                vis.quality.numquads,
            )
        ).encode()
    )
    return digest.digest()


class EGLLease:
    """Keep task-local GL assets across hard resets, rebuilding physics and scene each time."""

    def __init__(self, reuse_assets=False):
        self.context = None
        self.device = None
        self.reuse_assets = reuse_assets
        self.con = self.signature = None

    @contextmanager
    def acquire(self):
        from contextlib import nullcontext
        from robosuite.environments import base
        from robosuite.utils import binding_utils

        create = binding_utils.GLContext
        owner = self

        class TaskRenderer(binding_utils.MjRenderContextOffscreen):
            def _set_mujoco_context_and_buffers(self):
                # The multisampled EGL renderbuffer can change edge pixels across
                # redraws of an unchanged MjvScene. Lock one sample for every case.
                self.model._model.vis.quality.offsamples = 0
                signature = asset_signature(self.model._model)
                if owner.con is None or signature != owner.signature:
                    if owner.con is not None:
                        owner.con.free()
                    super()._set_mujoco_context_and_buffers()
                    owner.con, owner.signature = self.con, signature
                else:
                    self.con = owner.con
                assert self.con.offSamples == 0

            def __del__(self):
                # The lease owns both GL objects, including when MjSim is destroyed.
                pass

        def borrow(**kwargs):
            if self.context is None:
                self.context = create(**kwargs)
                self.device = kwargs["device_id"]
            if kwargs["device_id"] != self.device:
                raise RuntimeError("Cannot move a live EGL context to another GPU")
            return self

        # robosuite constructs the context inside _reset_internal. This patch is
        # bounded to a hard reset in a dedicated single-environment child.
        rendering = (
            patch.object(base, "MjRenderContextOffscreen", TaskRenderer)
            if self.reuse_assets
            else nullcontext()
        )
        with patch.object(binding_utils, "GLContext", borrow), rendering:
            yield

    def make_current(self):
        self.context.make_current()

    def free(self):
        # Called on each hard reset by MjRenderContext.__del__. The owning
        # benchmark releases the actual EGL context after closing the environment.
        pass

    def close(self):
        if self.con is not None:
            self.context.make_current()
            self.con.free()
            self.con = None
        if self.context is not None:
            self.context.free()
            self.context = None


class BoundaryCameras:
    """Keep sensor clocks intact while skipping renders whose pixels are never read."""

    def __init__(self, env, raw_obs):
        self.sensors = []
        for name in ("agentview_image", "robot0_eye_in_hand_image"):
            observable = env.env._observables[name]

            @wraps(observable._sensor)
            def cached(cache, frame=raw_obs[name]):
                return frame

            self.sensors.append((observable, observable._sensor, cached))
        self.active = True

    def enable(self, active):
        if active != self.active:
            for observable, real, cached in self.sensors:
                observable._sensor = real if active else cached
            self.active = active
