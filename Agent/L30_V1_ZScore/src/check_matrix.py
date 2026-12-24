"""Exercise both matrix sizes using a temporary copy of historical R05 C as a fixture only.
No model is run. Neither the temporary tables nor rendered text are published.
"""

from common import OUT, read, save, TIMING_CASES, action_blocks, SUITES
import tempfile, csv
from pathlib import Path
from unittest.mock import patch
import analysis30 as a
from inference import select_evaluations
import report30 as report


def run():
    assert {k: action_blocks(k) for k in TIMING_CASES} == dict(
        B0_N2=60, B0_N5=150, E1a=150, E1b=200, E1d=210, E1d_N6=180, E1c=160
    )
    actual = a.collect(a.CONTROL)
    v, eps = actual
    assert len(eps) == 2000 and v["successes"] == 1927
    # A single unmatched state must not be counted as a disagreement.
    alt = eps.copy()
    key = next(iter(eps))
    alt[key] = dict(eps[key], hash="different", win=1 - eps[key]["win"])
    check = a.pair(eps, alt)
    assert check["unmatched"] == 1 and check["paired"] == 1999 and check["W"] == check["L"] == 0
    for test, more in [(6.15, True), (6.7, False)]:
        artificial = {
            k: dict(total_ms=dict(mean=test if k == "E1b" else n), vis_ms=dict(mean=0), act_ms=dict(mean=0))
            for k, (_, _, n) in TIMING_CASES.items()
        }
        settings = select_evaluations(artificial)
        names = settings["eval_cases"]
        settings.update(batch1=artificial, batch4={k: dict(requests_per_s=0) for k in artificial})
        assert more == ("E1d_N6" in names) and len(names) == 5 + int(more)
        with tempfile.TemporaryDirectory(dir=OUT / "runtime/tmp") as d:
            temp = Path(d)
            save(temp / "checks/task_inputs.json", read(OUT / "checks/task_inputs.json"))
            with (
                patch.object(a, "OUT", temp),
                patch.object(a, "eval_labels", return_value=names),
                patch.object(a, "collect", return_value=actual),
            ):
                a.final()
            e = read(temp / "checks/evaluation.json")
            assert len(e["pairs"]) == len(names)
            for p in e["pairs"].values():
                assert (
                    p["overall"]["paired"] == 2000
                    and p["long"]["paired"] == 500
                    and p["overall"]["p_exact"] == 1.0
                )
            for f, n in [("per_episode_pairing.csv", 2000), ("per_task_results.csv", 40)]:
                with (temp / f).open() as h:
                    assert len(list(csv.DictReader(h))) == n
            s = read(OUT / "summary_metrics.json")
            s.update(
                stage=dict(label="FIXTURE"),
                eval_plan=names,
                decision=report.decisions(e, settings),
                latency=settings,
                paired=e["pairs"],
                evaluations={k: dict(v, wall_s=1, requests_s=0) for k in e["scores"]},
            )
            s.pop("eta", None)
            content = report.render(s)
            assert "E1b vs B0_N5" in content and "E1c vs E1a" in content and "E0b" not in content
            assert ("E1b vs E1d_N6" in content) == more
            assert all(label in (temp / "failure_analysis_long.md").read_text() for label in names)
    assert len(SUITES) == 4
    save(
        OUT / "checks/analysis_contract.json",
        dict(
            status="PASS",
            source="temporary R05 C fixture only",
            matrix_sizes=[5, 6],
            unmatched_hash_rejected=True,
            rollouts_launched=0,
            synthetic_outputs_retained=False,
        ),
    )


if __name__ == "__main__":
    run()
