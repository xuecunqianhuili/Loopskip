"""Only launched after the fresh M1 run has exported all 21,700 updates."""

import os
from controller import CHECK, TRAIN, EASY, stage, pool, ready, env_for, run_many, eval_round
from common import OUT, TIMING_CASES, STEPS, read, digest, eval_labels, OFFICIAL_SHA


def main():
    assert os.environ.get("TMUX") and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert read(CHECK / "official_contract.json")["status"] == "PASS"
    assert read(CHECK / "recording_contract.json")["status"] == "PASS"
    model = read(OUT / "training/M1/done.json")
    assert model["step"] == STEPS and model["finite"] and not model["unused"]
    assert digest(model["ema_path"]) == model["ema_sha256"]
    assert not (OUT / "training/M0").exists()
    ecards = pool()
    assert ecards == model["config"]["cards"] == list(range(8))
    primary = ecards[0]
    stage("LATENCY", card=primary)
    run_many([("latency", [EASY, "src/inference.py"], env_for([primary]))])
    latency = read(OUT / "latency_benchmark.json")
    assert set(latency["batch1"]) == set(latency["batch4"]) == set(TIMING_CASES)
    assert latency["weight_sha256"] == {"LoopedWAM-E": OFFICIAL_SHA, "M1": model["ema_sha256"]}
    assert len(eval_labels()) == 5 + int(latency["run_n6"])
    evaluate_remaining(ecards, eval_labels())


def evaluate_remaining(ecards, labels):
    primary = ecards[0]
    assert ecards == list(range(8))
    for case in labels:
        eval_round(case, ecards)
    ready([primary])
    stage("PROBES")
    run_many([("probes", [TRAIN, "src/probes.py"], env_for([primary]))])
    stage("ANALYSIS")
    run_many([("analysis", [TRAIN, "src/analysis30.py", "final"], os.environ.copy())])
    stage("COMPLETE")
    from report30 import verify

    verify()


if __name__ == "__main__":
    main()
