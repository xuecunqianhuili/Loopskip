"""Pinned in-process B1 prediction and deterministic assignment of whole simulator cells."""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import random
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

_BASE = Path(__file__).resolve().parent
_LOCK = json.loads((_BASE / "harness.lock.json").read_bytes())
_ROOT = Path(_LOCK["source"])


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _checked(file, digest):
    data = file.read_bytes()
    if _sha(data) != digest:
        raise RuntimeError(f"unexpected harness dependency: {file}")
    return data


def _load():
    actual = subprocess.check_output(["git", "--git-dir", str(_ROOT / ".git"), "rev-parse", "HEAD"]).decode().strip()
    if actual != _LOCK["commit"]:
        raise RuntimeError(f"unexpected harness checkout: {actual}")
    _checked(_BASE / "LICENSE.vla-eval", _LOCK["license_sha256"])
    files = {key: _checked(_ROOT / key, sha) for key, sha in _LOCK["sources_sha256"].items()}
    paths = [str(_ROOT / "src")]
    for wheel, sha in _LOCK["wheels_sha256"].items():
        path = _BASE / "wheels" / wheel
        _checked(path, sha)
        paths.append(str(path))
    # Only the model server is imported. Never import optional benchmark runtimes or open a connection.
    sys.path[:0] = paths
    try:
        from vla_eval.model_servers import PredictModelServer, SessionContext
        for filename in files:
            if filename.endswith("/orchestrator.py"):
                continue
            module = filename[4:-3].replace("/", ".").removesuffix(".__init__")
            if Path(sys.modules[module].__file__).resolve() != _ROOT / filename:
                raise RuntimeError(f"shadowed harness module: {module}")
        for wheel in paths[1:]:
            name = Path(wheel).name.split("-")[0]
            if not Path(sys.modules[name].__file__).is_relative_to(wheel):
                raise RuntimeError(f"shadowed harness dependency: {name}")
    finally:
        del sys.path[:len(paths)]
    # The full orchestrator requires a separate CLI registry and Pydantic. Compile precisely
    # its pinned static-sharding definition and its constant, with no rewrites or side effects.
    filename = "src/vla_eval/orchestrator.py"
    nodes = [n for n in ast.parse(files[filename]).body
             if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_SHARD_SHUFFLE_SEED")
             or (isinstance(n, ast.FunctionDef) and n.name == "_shard_work_items")]
    fragment = ast.Module(body=nodes, type_ignores=[])
    if _sha(ast.dump(fragment).encode()) != _LOCK["shard_ast_sha256"]:
        raise RuntimeError("unexpected sharding AST")
    scope = {"random": random, "Any": Any}
    exec(compile(fragment, str(_ROOT / filename), "exec"), scope)
    return PredictModelServer, SessionContext, scope["_shard_work_items"]


PredictModelServer, SessionContext, _shard_work_items = _load()
_SOURCE_HASH = _sha(Path(__file__).read_bytes())


def provenance() -> dict:
    """Return deterministic, JSON-safe material for the evaluator's deployment signature."""
    data = dict(_LOCK, adapter_sha256=_SOURCE_HASH, python=sys.version.split()[0],
                packages={p: importlib.metadata.version(p) for p in
                          ("numpy", "idna", "exceptiongroup", "typing_extensions")},
                dispatch="PredictModelServer.predict", assignment="cell_ordinal_modulo",
                max_batch_size=1, chunk_size=None, continuous_inference=False, laas=False)
    data["signature"] = _sha(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())
    return json.loads(json.dumps(data))


@lru_cache(maxsize=16)
def _permutation(n):
    # With one shard and equal sort keys, the harness exposes its exact seeded shuffle.
    return tuple(i for _, i in _shard_work_items([(0, i) for i in range(n)], 1, 0))


def shard(items, num_shards: int, shard_id: int) -> list:
    """Shard the complete ordered cell list before filtering completed cells.

    Pre-order once to cancel the harness shuffle and preserve the frozen GPU assignment.
    A cell contains its entire native seed stream. The cell contents are opaque here.
    """
    if type(num_shards) is not int or type(shard_id) is not int or not 0 <= shard_id < num_shards:
        raise ValueError("expected 0 <= shard_id < num_shards")
    items = list(items)
    ordered = [None] * len(items)
    for i, j in enumerate(_permutation(len(items))):
        ordered[j] = (i, items[i])
    result = _shard_work_items(ordered, num_shards, shard_id)
    if [i for i, _ in result] != list(range(shard_id, len(items), num_shards)):
        raise RuntimeError("harness changed fixed cell ownership")
    return [item for _, item in result]


class _Context(SessionContext):
    request: tuple[str, str, bool] | None = None


class _Single(PredictModelServer):
    def __init__(self, callback):
        super().__init__(max_batch_size=1, chunk_size=None, continuous_inference=False, laas=False)
        self.callback = callback

    def predict_batch(self, obs_batch, ctx_batch):
        # The synchronous harness entry PredictModelServer.predict forms one singleton.
        # This is its fixed single-request delegation, with no batch collector or timeout.
        if len(obs_batch) != 1 or len(ctx_batch) != 1 or self.max_batch_size != 1:
            raise ValueError("only singleton requests are supported")
        obs = obs_batch[0]
        path, text, timed = ctx_batch[0].request
        if "video.ego_view" in obs and len(obs["video.ego_view"]) != 1:
            raise ValueError("expected one GR1 observation")
        if "joint_action" in obs and obs["joint_action"]["vector"].shape != (14,):
            raise ValueError("expected one RoboTwin observation")
        return [{"native": self.callback(path, obs, text, timed=timed)}]


class _Session:
    def __init__(self, owner, session_id, episode_id):
        self.owner = owner
        self.context = _Context(session_id, episode_id, mode="sync")

    @property
    def step(self):
        return self.context.step

    def predict(self, path, obs, text, *, timed=False):
        with self.owner._lock:
            return self.owner._dispatch(self.context, path, obs, text, timed)

    __call__ = predict


class NativeB1:
    """One synchronous predictor per model, with an independent context per simulator episode."""

    def __init__(self, predict):
        self._server = _Single(predict)
        self._lock = Lock()
        self._active = {}

    def session(self, session_id, episode_id):
        """Create an explicit episode handle. Keep it for all replans in that episode."""
        return _Session(self, str(session_id), str(episode_id))

    def _dispatch(self, ctx, path, obs, text, timed):
        ctx.request = (path, text, timed)
        try:
            result = self._server.predict(obs, ctx)["native"]
        finally:
            ctx.request = None
        ctx._increment_step()
        return result

    def predict(self, path, obs, text, *, timed=False, session_id="0", episode_id="0"):
        with self._lock:
            key, episode = str(session_id), str(episode_id)
            ctx = self._active.get(key)
            if ctx is None or ctx.episode_id != episode:
                ctx = self._active[key] = _Context(key, episode, mode="sync")
            return self._dispatch(ctx, path, obs, text, timed)

    __call__ = predict
