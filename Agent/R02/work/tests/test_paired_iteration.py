"""Fixed-prefix comparisons for daily LIBERO iteration. No simulator or GPU required."""
import hashlib
import json

import pytest

from scripts.wam_libero.paired_iteration import SUITES, compare, main


def save_task(root, suite, task, outcomes, *, baseline=False):
    path = root / suite / (f"task{task}.json" if baseline else f"task{task:02d}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    eps = []
    for idx, success in enumerate(outcomes):
        state = hashlib.sha256(f"{suite}_{task}_{idx}".encode()).hexdigest()
        trace = [{"physical_step": 0, "action_gears": [0, 3], "action_depths": [4, 12], "total_ms": 6 + idx}]
        eps.append(dict(episode=idx, steps=8, seed=42, success=success, initial_state_sha256=state,
                        trace=[] if baseline else trace))
    row = dict(suite=suite, seed=42, trials=len(eps), successes=sum(outcomes), episodes=eps,
               run_config={"steps": 2}, evaluator={"timing": "single_graph"})
    if baseline:
        row["task"] = task
    else:
        row.update(task_id=task, action_horizon=32, executed_actions=10)
    path.write_text(json.dumps(row))
    return path


@pytest.fixture
def data(tmp_path):
    run, baseline, out = (tmp_path / child for child in ("test", "baseline", "report"))
    for suite in SUITES:
        save_task(run, suite, 3, [True, True])
        save_task(baseline, suite, 3, [False, True, True, True], baseline=True)
    argv = ["--run", str(run), "--baseline", str(baseline), "--out", str(out), "--tasks", "3", "--trials", "2"]
    return run, baseline, out, argv


def test_full_subset_and_statistical_units(data):
    run, base, out, argv = data
    main(argv)
    report = json.loads((out / "paired_iteration.json").read_text())
    assert report["status"] == "complete"
    assert list(report["suites"]) == list(SUITES)
    assert report["timing_chunks"] == {"single_graph": 8}
    metrics = report["overall"]
    assert metrics["planned"] == metrics["paired_episodes"] == 8
    assert metrics["baseline_success_rate"] == 0.5
    assert metrics["diff_pp"] == 50
    assert metrics["run_only_wins"] == 4
    assert metrics["mean_action_depth"] == 8
    assert metrics["mean_chunk_ms"] == 6.5
    assert metrics["p95_chunk_ms"] == 7
    assert metrics["bootstrap_ci95_pp"][0] < 50 < metrics["bootstrap_ci95_pp"][1]
    assert metrics == compare(run, base, [3], 2)["overall"]
    md = (out / "paired_iteration.md").read_text()
    assert "非 RTX 3090" in md and "不作正式验收" in md and "50.00%" in md


def test_partial_hash_matching_and_missing_task(data):
    run, base, out, argv = data
    (run / SUITES[0] / "task03.json").unlink()
    path = base / SUITES[1] / "task3.json"
    bad = json.loads(path.read_text())
    bad["episodes"][0]["initial_state_sha256"] = "f" * 64
    bad["episodes"][1].pop("initial_state_sha256")
    path.write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        main(argv)
    assert not out.exists()
    main(argv + ["--partial"])
    report = json.loads((out / "paired_iteration.json").read_text())
    assert report["status"] == "partial" and len(report["exclusions"]) == 4
    assert report["overall"]["observed"] == 6
    assert report["overall"]["paired_episodes"] == 4
    assert report["suites"][SUITES[0]]["success_rate"] is None
    assert report["suites"][SUITES[1]]["diff_pp"] is None


@pytest.mark.parametrize("damage", ["count", "seed", "duplicate", "boundary", "nonfinite", "config", "alias"])
def test_corruption_is_not_counted_as_failure(data, damage):
    run, _, out, argv = data
    path = run / SUITES[1] / "task03.json"
    row = json.loads(path.read_text())
    if damage == "count":
        row["successes"] = 1
    elif damage == "seed":
        row["episodes"][0]["seed"] = 123
    elif damage == "duplicate":
        row["episodes"][1]["episode"] = 0
    elif damage == "boundary":
        row["episodes"][0]["trace"][0]["physical_step"] = 1
    elif damage == "nonfinite":
        row["episodes"][0]["trace"][0]["total_ms"] = float("nan")
    elif damage == "config":
        row["run_config"]["checkpoint"] = "other"
    elif damage == "alias":
        path.with_name("task3.json").write_text(path.read_text())
    path.write_text(json.dumps(row))
    with pytest.raises(SystemExit):
        main(argv + ["--partial"])
    assert not out.exists()


def test_empty_partial_default_size(data):
    run, base, out, argv = data
    for path in run.glob("*/task*.json"):
        path.unlink()
    main(argv[:6] + ["--partial"])
    metrics = json.loads((out / "paired_iteration.json").read_text())["overall"]
    assert metrics["planned"] == 200 and metrics["paired_episodes"] == 0
    assert metrics["mean_chunk_ms"] is None and metrics["bootstrap_ci95_pp"] is None
