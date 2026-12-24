from resources import *
from fetch import sha
import sys

REPO = OUT.parents[1]
OFF = REPO / "third_git/LoopedWAM"
WAN = REPO / "checkpoints/Wan2.1-T2V-1.3B"
MODEL = {"gr1": "robocasa_gr1", "twin": "robotwin50"}


def check_wan():
    for line in (OUT / "review/wan.sha256").read_text().splitlines():
        h, name = line.split()
        if sha(WAN / name) != h:
            raise ValueError("Wan asset changed " + name)


def validated(bench):
    version = subprocess.check_output(["git", "-C", OFF, "rev-parse", "HEAD"], text=True).strip()
    if version != "51aac2536c4857275a66f0229ad02a1351a5c341" or subprocess.check_output(
        ["git", "-C", OFF, "status", "--porcelain"]
    ):
        raise ValueError("official working tree or revision changed")
    off = {k: h for h, k in (l.split() for l in (OUT / "weights/SHA256SUMS").read_text().splitlines())}
    m = {k: v for k, v in EXPECTED.items() if k.startswith(MODEL[bench] + "/")}
    for k, h in m.items():
        if off[k] != h or sha(OUT / "weights" / k) != h:
            raise ValueError(f"invalid {k}")
    return dict(commit=version, revision=REV, files=m, wan=sha(OUT / "review/wan.sha256"))


def inspect(bench):
    basis = validated(bench)
    from policy13 import elastic, SPECS
    import torch
    from loopedwam.data.normalizer import MODES, load_normalizers

    p = OUT / "weights" / MODEL[bench] / "LoopedWAM-E"
    t = time.monotonic()
    obj, state = elastic.load_elastic(p / "policy.pt", WAN / "Wan2.1_VAE.pth", device="cpu")
    name, dim, e, ck, st = SPECS[bench]
    assert state["format_version"] == elastic.ELASTIC_FORMATS[name]
    assert obj.parent.action_dim == obj.parent.proprio_dim == dim
    assert all(not x.requires_grad for x in obj.parameters())
    stats = load_normalizers(p / "dataset_stats.json", MODES[name])
    assert all(
        x.scale.shape == (dim,) and x.offset.shape == (dim,) and torch.isfinite(x.scale + x.offset).all()
        for x in stats.values()
    )
    config = {
        k: v
        for k, v in state.items()
        if k not in ["mot", "step_condition", "student_action", "proprio_encoder", "optimizer", "training_state"]
    }
    report = dict(
        **basis,
        location=str(p),
        strict_cpu=True,
        benchmark=bench,
        configuration=config,
        action_dim=dim,
        proprio_dim=dim,
        H=32,
        E=e,
        torch=str(torch.__version__),
        parameters=sum(x.numel() for x in obj.parameters()),
        schedule=obj.student.virtual_schedule(),
        normalization=MODES[name],
        keys={k: len(v) for k, v in state.items() if isinstance(v, dict)},
        seconds=time.monotonic() - t,
    )
    report = json.loads(json.dumps(report, default=str))
    atomic(OUT / "checks" / f"{bench}_load.json", report)
    print(json.dumps(report, ensure_ascii=False)[:1400])


if __name__ == "__main__":
    inspect(sys.argv[1])
