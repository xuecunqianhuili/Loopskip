"""Read-only L30 Gate 0 evidence. Never creates a CUDA context or starts a job."""
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise SystemExit("Run via reproduce_commands.sh with CUDA invisible and assertions enabled")

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
os.chdir(ROOT)
UPSTREAM = ROOT / "third_git/LoopedWAM"
sys.path[:0] = [str(UPSTREAM / "src"), str(UPSTREAM / "scripts")]
from loopedwam.models.donors import NATIVE_CONFIG, DONOR_LAYERS, read_native_wan, expert_configs
from loopedwam.models.wan_video_dit import WanVideoDiT
from prepare_data import LIBERO_SUITES, prepare_libero

WAN = Path(os.getenv("L30_AUDIT_WAN", str(ROOT / "checkpoints/Wan2.1-T2V-1.3B"))).resolve()
HARNESS = Path("/home/shared/RoboSIM/vla-evaluation-harness")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(2**21), b""):
            h.update(buf)
    return h.hexdigest()


def native():
    paths = sorted(WAN.glob("diffusion_pytorch_model*.safetensors"))
    result = dict(root=str(WAN), expected=NATIVE_CONFIG, donor_subset=DONOR_LAYERS,
                  files={p.name: str(p.resolve()) for p in sorted(WAN.iterdir())},
                  config_present=(WAN / "config.json").is_file(), tensor_files=len(paths),
                  dit_sha256={p.name: sha(p) for p in paths} or None)
    if not paths and result["config_present"]:
        result.update(status="BLOCKED", reason="No complete diffusion_pytorch_model*.safetensors")
        return result
    try:
        state = read_native_wan(WAN)
    except (OSError, ValueError) as exc:
        result.update(status="BLOCKED", reason=f"{type(exc).__name__} {exc}")
        return result
    config, _ = expert_configs(7, num_layers=30)
    with torch.device("meta"):
        expected = WanVideoDiT(**dict(config, ffn_dim=8960)).state_dict()
    mismatches = sorted(k for k in expected.keys() | state.keys()
                        if k not in state or k not in expected or state[k].shape != expected[k].shape)
    result.update(status="BLOCKED" if mismatches else "SHAPES_OK_VERIFY_PROVENANCE",
                  mismatched_keys=mismatches)
    return result


def candidates():
    # Inspect tensor metadata without allocating weights or loading executable pickle code.
    records = {}
    files = [*sorted(Path("checkpoints/LoopedWAM/libero").glob("*/policy.pt")),
             Path("Agent/R04/training/checkpoints/epoch_10.pt"),
             Path("/home/shared/EasyWAM/OpenMOSS-Team/EasyWAM-MoT-Joint-Wan22/libero_mot_joint_wan22.pt"),
             Path("/home/shared/FastWAM/yuanty/fastwam/libero_uncond_2cam224.pt"),
             Path("/home/shared/FastWAM/m1ku2/fastwam_libero_joint/checkpoints/weights/step_040000.pt")]
    for p in files:
        obj = torch.load(p, weights_only=True, map_location="meta", mmap=True)
        rec = {}
        for group, prefix, name in [("mot", "mixtures.video.", "video"),
                                    ("mot", "mixtures.action.", "action"),
                                    ("student_action", "", "student_action")]:
            if group not in obj:
                continue
            keys = {k[len(prefix):]: v.shape for k, v in obj[group].items() if k.startswith(prefix)}
            ids = sorted({int(k.split(".")[1]) for k in keys if k.startswith("blocks.")})
            rec[name] = dict(block_indices=ids, num_blocks=len(ids), q=keys["blocks.0.self_attn.q.weight"],
                             ffn=keys["blocks.0.ffn.0.weight"])
        records[str(p.resolve())] = rec
    return records


def data_audit():
    source = Path("data/libero/lerobot_v30")
    prep = Path("data/prepared/libero")
    suites = {}
    for suite in LIBERO_SUITES:
        p = source / (suite + "_no_noops_lerobot") / "meta/info.json"
        m = read(p)
        assert m["splits"] == {"train": f'0:{m["total_episodes"]}'}
        suites[suite] = {k: m[k] for k in ("codebase_version", "splits", "fps", "total_frames", "total_episodes")}
        suites[suite]["fields"] = {k: m["features"][k]["names"]["motors"] for k in ("action", "observation.state")}
    a, s, ids, prompts, lens, eps, _, extra = prepare_libero(source)
    ref = read("Agent/R04/training/inputs.sha256.json")
    p = prep / "windows.npz"
    digest = sha(p)
    assert digest == ref[str(p.resolve())]
    with np.load(p) as cache:
        for k, expected in dict(actions=a, states=s, prompt_id=ids, episode_lengths=lens,
                                episode_starts=np.cumsum([0] + lens[:-1]), timestamps=extra["timestamps"]).items():
            assert np.array_equal(cache[k], expected), k
    assert eps == read(prep / "episodes.json") and prompts == read(prep / "prompts.json")
    assert np.isfinite(a).all() and np.isfinite(s).all()
    values, counts = np.unique(a[:, 6], return_counts=True)
    return dict(source=str(source.resolve()), suites=suites, frames=len(a), episodes=len(lens), prompts=len(prompts),
                prepared_sha256=digest, raw_matches_r04=True, observation_cache=read(prep / "observations/metadata.json"),
                gripper_command_counts={str(float(x)): int(n) for x, n in zip(values, counts)},
                gripper_state_unique=[int(np.unique(s[:, i]).size) for i in (6, 7)],
                action_min=a.min(0).tolist(), action_max=a.max(0).tolist())


def history():
    result = {}
    paths = {"LoopedWAM-E K4 N2": Path("results/libero/baselines/loopedwam_e_ka4_n2")}
    for round_id, tag in [("R04", "E1"), ("R04", "E3"), ("R05", "B"), ("R05", "C")]:
        paths[f"{round_id} {tag}"] = Path("Agent") / round_id / "results" / tag
    for label, root in paths.items():
        summary = read(root / "summary.json")
        counts, tasks, paired, db_count = {}, {}, [], 0
        for suite in LIBERO_SUITES:
            tasks[suite] = []
            for t in range(10):
                fname = f"task{t}.json" if label.startswith("Looped") else f"task{t:02}.json"
                report = read(root / suite / fname)
                episodes = report["episodes"]
                assert report["suite"] == suite and report.get("task_id", report.get("task")) == t
                assert [ep["episode"] for ep in episodes] == list(range(50))
                wins = sum(ep["success"] for ep in episodes)
                assert report["successes"] == wins
                tasks[suite].append(wins)
                if label.startswith("Looped"):
                    continue
                folder = root.parents[1] / "recordings" / root.name / suite / f"task{t:02}"
                db, = folder.glob("recording-*.sqlite")
                with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as con:
                    rows = list(con.execute("SELECT episode_id,status,steps,metrics FROM episode_results ORDER BY episode_id"))
                db_count += 1
                assert len(rows) == 50
                hashes = set()
                for i, (idx, status, steps, metrics) in enumerate(rows):
                    ep, meta = episodes[i], json.loads(metrics)
                    assert idx == i and status in ("success", "fail")
                    assert ep["steps"] == steps and ep["success"] == meta["success"] == (status == "success")
                    h = meta["initial_state_sha256"]
                    assert ep["initial_state_sha256"] == h and re.fullmatch("[0-9a-f]{64}", h)
                    hashes.add(h)
                    paired.append([suite, t, i, h, int(ep["success"]), steps])
                assert len(hashes) == 50
            counts[suite] = sum(tasks[suite])
            assert counts[suite] == summary["suites"][suite]["successes"]
            assert summary["suites"][suite]["trials"] == 500
        if "overall" in summary:
            assert summary["overall"]["successes"] == sum(counts.values())
        result[label] = dict(root=str(root), counts=counts, total=sum(counts.values()), per_task=tasks,
                             task_json_count=40, sqlite_count_checked=db_count, matched_hashes=len(paired),
                             tuples_sha256=hashlib.sha256(json.dumps(paired).encode()).hexdigest() if paired else None)
    return result


def harness():
    cmd = ["git", f"--git-dir={HARNESS}/.git", f"--work-tree={HARNESS}"]
    commit = subprocess.check_output(cmd + ["rev-parse", "HEAD"], text=True).strip()
    assert commit.startswith("a7d3f9d7f")
    subprocess.run(cmd + ["diff", "--quiet", "HEAD", "--", "src"], cwd=HARNESS, check=True)
    return dict(path=str(HARNESS), commit=commit, tracked_source_matches=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--native"]:
        result = native()
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["status"] == "SHAPES_OK_VERIFY_PROVENANCE" else 2)
    output = dict(native=native(), checked_candidates=candidates(), data=data_audit(),
                  harness=harness(), historical=history())
    assert not torch.cuda.is_initialized()
    print(json.dumps(output, ensure_ascii=False, indent=2))
