"""Regression checks against the compact LIBERO history, without local agent trees."""
import csv
import io

import pytest

from scripts.wam_libero.export_history import OUT, derive, mcnemar


@pytest.fixture
def inputs():
    return {file: (OUT / file).read_bytes()
            for file in ("sources.csv", "outcomes.csv", "gears.csv", "r08b_cost.csv")}


def test_offline_recomputation(inputs):
    computed = derive(inputs)
    assert all((OUT / f).read_bytes() == data for f, data in computed.items())
    cases = list(csv.DictReader(io.StringIO(computed["runs.csv"].decode())))
    assert len(cases) == 63 and sum(int(r["n"]) for r in cases) == 126000
    pairs = {(r["X"], r["Y"], r["scope"]): r for r in
             csv.DictReader(io.StringIO(computed["paired.csv"].decode()))}
    for key, wins, losses in [
        (("B.A0", "B.A1", "all"), 39, 39),
        (("B.V2", "B.VC", "long"), 23, 15),
        (("C.D1", "B.A1", "all"), 0, 0),
        (("C.D2", "C.D0", "all"), 38, 35),
        (("C.D2", "C.D3", "long"), 23, 24),
    ]:
        assert (int(pairs[key]["W"]), int(pairs[key]["L"])) == (wins, losses)
    assert mcnemar(0, 0) == 1.0
    assert mcnemar(3, 0) == mcnemar(0, 3) == 0.25


@pytest.mark.parametrize("bad", ["duplicate", "partial", "changed_outcome", "states"])
def test_reject_mismatches(inputs, bad):
    lines = inputs["outcomes.csv"].splitlines(keepends=True)
    if bad == "duplicate":
        lines[1] = lines[2]
    elif bad == "partial":
        lines.pop()
    elif bad == "changed_outcome":
        lines[1] = lines[1][:-2] + (b"1\n" if lines[1].endswith(b"0\n") else b"0\n")
    else:
        rows = inputs["sources.csv"].splitlines(keepends=True)
        row = rows[-1].split(b",")
        row[5] = b"0" * 64
        rows[-1] = b",".join(row)
        inputs["sources.csv"] = b"".join(rows)
    inputs["outcomes.csv"] = b"".join(lines)
    with pytest.raises(ValueError):
        derive(inputs)
