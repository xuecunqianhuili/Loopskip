"""Protocol checks use temporary directories and never run a training job."""
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from loopskip.wam.collect_results import paired_test
from loopskip.wam.experiment_audit import (
    audit_artifacts, log_complete, required_runs, required_timings, run_problem, valid_timing,
)


def test_failed_rollout_worker_requires_verified_outputs(tmp_path, capsys):
    from loopskip.wam.eval_libero import check_worker_exits, task_path

    suite = "libero_goal"
    args = SimpleNamespace(suites=[suite], tasks=[0, 1], official=False, out=tmp_path,
                           trials=1, seed=42, max_steps=20, run_config={"steps": 2})
    exits = {"4": 0, "5": 0, "7": 1}
    (tmp_path / suite).mkdir()
    for task in args.tasks:
        row = dict(suite=suite, task_id=task, trials=1, seed=42, successes=1,
                   episodes=[dict(episode=0, steps=8, success=True)], run_config=args.run_config)
        path = task_path(args, suite, task)
        with pytest.raises(SystemExit, match="preserved for resume"):
            check_worker_exits(args, exits)
        path.write_text(json.dumps(row))
    check_worker_exits(args, exits)
    assert "All requested tasks verified" in capsys.readouterr().out
    for invalid in ["{", dict(row, episodes=[]), dict(row, run_config={"steps": 5}),
                    dict(row, episodes=[dict(episode=0, steps=21, success=True)])]:
        path.write_text(invalid if isinstance(invalid, str) else json.dumps(invalid))
        with pytest.raises(SystemExit, match="task01.json"):
            check_worker_exits(args, exits)


def test_scripts_cover_readme_matrix(tmp_path):
    scripts = tmp_path / "scripts/wam_libero"
    shutil.copytree(Path(__file__).resolve().parents[1] / "scripts/wam_libero", scripts)
    for name in ("LoopedWAM", "LoopedWAM-E"):
        ckpt = tmp_path / "checkpoints/LoopedWAM/libero" / name / "policy.pt"
        ckpt.parent.mkdir(parents=True)
        ckpt.write_text("test")

    def commands(tier, stage, *args):
        # Shell expansion and defaults run as usual. Capture evaluator commands instead of running the GPU.
        code = """
        python() { printf '%s\\n' "$*"; }
        export -f python
        bash "$@"
        """
        env = dict(os.environ, TIER=tier, SKIP_OFFICIAL="0", OFFICIAL_ONLY="0", RUN_QUICK="1")
        env.pop("TRIALS", None)
        output = subprocess.check_output(
            ["bash", "-c", code, "_", str(scripts / stage), *args], cwd=tmp_path, env=env, text=True)
        calls = [line.split() for line in output.splitlines() if " --out " in line]
        return {Path(c[c.index("--out")+1]).name: c for c in calls}

    launcher = "04_eval_all_libero.sh"
    quick, core, full = [commands(tier, launcher) for tier in ("quick", "core", "full")]
    short = commands("core", "06_horizon_study.sh", "paired", "8")
    long = commands("core", "06_horizon_study.sh", "paired", "32")
    assert list(map(len, (quick, core, full, short, long))) == [4, 10, 24, 4, 8]
    assert set(quick) <= set(long) and set(core) <= set(full)
    assert set(required_runs()) == set(full) | set(short) | set(quick)
    for tag, cmd in {**quick, **full, **short}.items():
        assert cmd[:2] == ["-m", "loopskip.wam.eval_libero"]
        assert ("--official" in cmd) == (required_runs()[tag] == "baselines")
        assert Path(cmd[cmd.index("--out")+1]).parent.name == required_runs()[tag]
        assert cmd[cmd.index("--trials")+1] == ("20" if tag in quick else "50")
        assert ("--suites" in cmd) == (tag in quick)
        assert tag.endswith("_n" + cmd[cmd.index("--steps")+1])
    assert len({c[c.index("--router")+1] for tag, c in full.items() if tag.startswith("joint2d_")}) == 1


def test_missing_items_and_mismatched_pairs(tmp_path):
    root = tmp_path
    errors = dict.fromkeys(required_runs(), "missing summary")
    missing = audit_artifacts(root, errors, {}, [])["missing_checklist"]
    assert len({item.split("/")[0] for item in missing}) == 9
    assert "static_gears/static_g5_n2" in missing
    assert "baselines/loopedwam_e_ka2_n2" in missing
    assert len(required_timings()) == 41
    assert not valid_timing({"gpu_name": "NVIDIA A800-SXM4-80GB", "batch_size": 1})
    for name in ("a", "b"):
        dst = root / name / "libero_goal"
        dst.mkdir(parents=True)
        episode = dict(episode=0, success=True, initial_state_sha256=name*64)
        (dst / "task00.json").write_text(json.dumps(dict(task_id=0, episodes=[episode])))
    pair = paired_test(root / "a", root / "b")
    assert pair["status"] == "initial_state_mismatch" and "mcnemar_exact_p" not in pair


def test_run_requires_all_episodes_and_correct_replanning(tmp_path):
    folder = tmp_path / "dynamic_routing/h8_e8_joint2d_dual_balanced_n2"
    summary = dict(action_horizon=8, executed_actions=8, seed=42, mode="router", video_mode="auto",
                   router="joint.pt", epsilon=[0.08, 0.16], steps=2, fixed_noise=True,
                   decision_mode="error_threshold", suites={}, overall={"macro_success_rate": 1.})
    trace = [dict(physical_step=t, action_depths=[6, 12], video_depth=12, video_gate_used=True,
                  gripper_cmd=1, contact_delta=0)
             for t in (0, 8)]
    episodes = [dict(episode=i, success=True, initial_state_sha256=f"{i:064x}", steps=9,
                     jerk_2nd_mse=0, trace=trace) for i in range(50)]
    for suite in ("libero_spatial", "libero_goal", "libero_object", "libero_10"):
        (folder / suite).mkdir(parents=True)
        summary["suites"][suite] = dict(successes=500, trials=500, success_rate=1., tasks_completed=10)
        for i in range(10):
            path = folder / suite / f"task{i:02d}.json"
            task = dict(suite=suite, task_id=i, trials=50, successes=50, seed=42, episodes=episodes)
            path.write_text(json.dumps(task))
    routing = {}
    assert run_problem(folder, summary, routing) is None
    report = routing[folder.name]
    assert report["plans"] == report["video_gate_calls"] == report["fast12_plans"] == 4000
    assert report["single_video_depth_in_auto"] and not report["single_gear"]
    trace[-1]["video_gate_used"] = False
    path.write_text(json.dumps(task))
    assert "bypassed" in run_problem(folder, summary)
    trace[-1]["video_gate_used"] = True
    trace[-1]["action_depths"] = [6, 18]
    path.write_text(json.dumps(task))
    assert "incompatible" in run_problem(folder, summary)
    trace[-1]["action_depths"] = [6, 12]
    trace[-1]["physical_step"] = 10
    path.write_text(json.dumps(task))
    assert "telemetry" in run_problem(folder, summary)
    path.unlink()
    assert "missing" in run_problem(folder, summary)


def test_training_log_requires_every_update(tmp_path):
    log = tmp_path / "train.jsonl"
    row = dict(local=1., end=2., grip=3., anchor=.1, grad_norm=.1, seconds=1., of=2)
    log.write_text(json.dumps(dict(row, update=1))+"\n")
    assert not log_complete(log, 2)
    log.write_text(log.read_text()+json.dumps(dict(row, update=2))+"\n")
    assert log_complete(log, 2)


def test_resume_preserves_pre_checkpoint_log_and_archives_partial_tail(tmp_path):
    from loopskip.wam.training_log import align_training_log
    log = tmp_path / "metrics.jsonl"
    prefix = b'{"update": 1}\n{"update": 2}\n'
    previous = prefix + b'{"update": 3}\n{"upda'
    log.write_bytes(previous)
    align_training_log(log, 2)
    assert log.read_bytes() == prefix
    align_training_log(log, 2)
    assert [p.read_bytes() for p in tmp_path.glob("*.before_resume.*")] == [previous]
    log.write_bytes(prefix + b'{"update": 3}\n')
    align_training_log(log, 3)
    assert [json.loads(line)["update"] for line in log.read_text().splitlines()] == [1, 2, 3]
    router = tmp_path / "joint_train.jsonl"
    router.write_bytes(b'{"epoch": 1}\n')
    align_training_log(router)
    assert not router.stat().st_size
    assert next(tmp_path.glob("joint_train.jsonl.before_resume.*")).read_bytes() == b'{"epoch": 1}\n'


def test_timing_requires_documented_warmup_and_run_count():
    row = dict(gpu_name="NVIDIA GeForce RTX 3090", batch_size=1, action_horizon=32, executed_actions=10,
               warmup=20, runs=100, steps=2, mean_total_ms=100, p50_total_ms=95, p95_total_ms=110,
               chunk_hz=10, mean_vae_ms=10, mean_video_prefill_ms=40, mean_router_ms=5,
               mean_action_denoise_ms=45, peak_vram_mb=4000, gear_histogram=[200, 0, 0, 0, 0, 0, 0])
    assert valid_timing(row)
    assert not valid_timing(dict(row, warmup=19))
    assert not valid_timing(dict(row, runs=1, gear_histogram=[2, 0, 0, 0, 0, 0, 0]))


def test_restricted_router_labels_and_telemetry(tmp_path):
    import torch
    import yaml
    from loopskip.wam.stage2 import compute_wam_gear_errors, fit_router_and_gate

    base = Path(__file__).resolve().parents[1]
    configs = [base / "configs/wam_libero/stage2_wam_router.yaml",
               *(base / "results/libero/oracle_and_router_fit").glob("*stage2_wam_router.yaml")]
    for path in configs:
        cfg = yaml.safe_load(path.read_text())
        assert cfg["epsilon"] == [0.08, 0.16] and cfg["target_depth"] == 12
        assert cfg["calibrate_families"] == ["joint", "state"]

    z = torch.zeros(4, 8, 7)
    v = torch.randn_like(z)
    pad = torch.zeros(4, 8, dtype=torch.bool)
    old = compute_wam_gear_errors(dict.fromkeys(range(7), v), z, pad)[:, 3]
    assert torch.equal(old, compute_wam_gear_errors({3: v}, z, pad, gears=(3,))[:, 0])

    shards = tmp_path / "shards"
    shards.mkdir()
    # Oracle sees a row with zero error, two intermediate cases and one fallback.
    errors = torch.tensor([[0.] * 7, [.3, .1, .1, .1, .1, .1, 0.],
                           [.4, .4, .4, .4, .1, .1, 0.], [.5] * 6 + [0.]])
    torch.save(dict(errors=errors, joint=torch.randn(4, 6), state=torch.randn(4, 3),
                    tau=torch.ones(4), contact=torch.zeros(4), video_gate=torch.randn(4, 4),
                    fast_video_err=errors[:, 3]), shards / "demo.pt")
    (tmp_path / "labels_manifest.json").write_text(json.dumps(dict(
        backbone_identity="test", files=dict(train=["demo.pt"], valid=["demo.pt"]))))
    cfg.update(output=str(tmp_path), epochs=1, width=8, video_gate_width=8, router_batch=2)
    for family in ("joint", "state", "skip", "loop"):
        fit_router_and_gate(cfg, family, torch.device("cpu"))
        log = tmp_path / f"{family}_train.jsonl"
        assert log_complete(log, 1, router=True, family=family)
        row = json.loads(log.read_text())
        if family in ("skip", "loop"):
            assert row["label_mode"] == "fixed" and row["epsilon"] == [0.08, 0.16]
            assert "oracle_gear_histogram" not in row["train"]["single_gear"]
            log.write_text(json.dumps(dict(row, epsilon=[0.01, 0.02])) + "\n")
            assert not log_complete(log, 1, router=True, family=family)
        else:
            assert row["label_mode"] == "target_depth"
