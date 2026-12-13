"""Paired success comparison with initial-state validation and bootstrap CI."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


def records(root, policy):
    result = {}
    for path in Path(root).glob("task*_ep*.json"):
        row = json.loads(path.read_text())
        if row["policy"] != policy:
            continue
        if row["error"] is not None:
            raise ValueError(f"Unresolved episode error: {path}")
        key = (row["task"], row["episode"], row["seed"])
        if key in result:
            raise ValueError(f"Duplicate episode: {key}")
        result[key] = row
    return result


def paired(left, right, draws=5000, seed=0):
    if not left or left.keys() != right.keys():
        raise ValueError("Require identical nonempty task/episode/seed sets")
    keys = sorted(left)
    for key in keys:
        if not left[key].get("initial_state_sha256") or left[key]["initial_state_sha256"] != right[key].get("initial_state_sha256"):
            raise ValueError(f"Initial-state pairing cannot be verified: {key}")
    a = np.array([left[k]["success"] for k in keys], dtype=int)
    b = np.array([right[k]["success"] for k in keys], dtype=int)
    difference = a - b
    wins, losses = int((difference > 0).sum()), int((difference < 0).sum())
    discordant = wins + losses
    pvalue = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2**discordant) if discordant else 1.
    rng = np.random.default_rng(seed)
    means = [difference[rng.integers(len(keys), size=len(keys))].mean() for _ in range(draws)]
    return {"episodes": len(keys), "left_success": float(a.mean()), "right_success": float(b.mean()),
            "difference_percentage_points": float(difference.mean() * 100), "ci95_percentage_points": (np.percentile(means, [2.5, 97.5]) * 100).tolist(),
            "left_only_success": wins, "right_only_success": losses, "mcnemar_exact_p": pvalue,
            "initial_states_verified": True, "bootstrap_unit": "paired episode; report training seeds separately"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--left", required=True)
    p.add_argument("--right", required=True)
    p.add_argument("--left-policy", required=True)
    p.add_argument("--right-policy", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    result = paired(records(args.left, args.left_policy), records(args.right, args.right_policy))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
