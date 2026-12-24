"""The entire evaluation matrix and a preassigned GPU and slot for every task."""
from common import OUT, C, SUITES, OFFICIAL_MODEL, read

RULERS = ("Ruler1", "Ruler2")
B0 = ("B0_32_10_N5", "B0_32_8_N5")
H8 = ("H8_ep10_N5", "H8_ep20_N5", "H8_ep30_N5")
CASES = B0 + H8 + ("H8_best_N2",)
TIMINGS = ("B0_32_10_N5", "B0_32_10_N2", "H8_best_N5", "H8_best_N2")


def spec(case):
    assert case in RULERS + CASES + TIMINGS
    n = 2 if case.endswith("_N2") else 5
    if case in RULERS or case.startswith("B0_"):
        return OFFICIAL_MODEL, 32, 10 if case.startswith("B0_32_10_") else 8, n
    if case.startswith("H8_best_"):
        case = read(C / "winner.json")["case"]
        assert case in H8
    return OUT / "weights" / (case[:-3] + "_ema.pt"), 8, 8, n


def placement():
    # 10 Long followed by 30 non-Long. On cards 0,1 there are two Long,
    # on the other six there is one Long. The two shortest tasks share
    # a single slot in series. This map also applies to both ruler runs.
    result = {}
    non_long = [(s, t) for s in (SUITES[1], SUITES[0], SUITES[2]) for t in range(10)]
    for gpu in range(8):
        keys = [(SUITES[3], gpu)]
        if gpu < 2:
            keys.append((SUITES[3], gpu + 8))
        count = 5 - len(keys)
        short = non_long[(gpu - 2) % 8::8]
        assert len(short) == count
        for key, slot in zip(keys + short, list(range(len(keys))) + [2, 2, 3] + ([1] if count == 4 else []), strict=True):
            result[key] = (gpu, slot)
    assert len(result) == 40
    return result
