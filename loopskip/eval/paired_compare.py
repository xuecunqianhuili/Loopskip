import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def records(directory):
    pairs = {}
    for path in directory.glob("*/episodes.jsonl"):
        with path.open() as source:
            for row in map(json.loads, source):
                key = path.parent.name, row["episode"], row["seed"]
                if key in pairs or not row["initial_state_sha256"]:
                    raise ValueError(f"Invalid pair {key}")
                pairs[key] = row["initial_state_sha256"], int(row["success"])
    return pairs


def compare(left, right):
    first, second = records(left), records(right)
    if not first or first.keys() != second.keys():
        raise ValueError("Mismatched task, episode or seed")
    if any(value[0] != second[key][0] for key, value in first.items()):
        raise ValueError("Mismatched initial states")
    differences = np.array([first[key][1] - second[key][1] for key in sorted(first)])
    wins, losses = int(sum(differences > 0)), int(sum(differences < 0))
    probability = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    generator = np.random.default_rng(42)
    draws = [generator.choice(differences, len(differences)).mean() for _ in range(5000)]
    return dict(episodes=len(first), difference_pp=differences.mean() * 100, mcnemar_p=probability,
                left_only=wins, right_only=losses, ci95_pp=(np.quantile(draws, [0.025, 0.975]) * 100).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(compare(arguments.left, arguments.right), indent=2))
