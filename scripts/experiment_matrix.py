"""Produce a reviewable command manifest; never start a cluster job implicitly."""
import argparse
import json
from pathlib import Path
import shlex


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage1-config", default="configs/robomimic_state.local.yaml")
    p.add_argument("--stage2-config", default="configs/stage2_router_robomimic.yaml")
    p.add_argument("--output", default="outputs/experiment_matrix.json")
    p.add_argument("--root", default="outputs/robomimic_matrix")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = p.parse_args()
    jobs = []
    variants = {"static2": ["train.mode=static", "train.gear=0"], "static12": ["train.mode=static", "train.gear=3"],
                "static42": ["train.mode=static", "train.gear=6"], "elastic": [], "no_xsa": ["model.use_xsa=false"],
                "no_loop_embedding": ["model.loop_aware=false"], "no_distill": ["train.distill_weight=0"],
                "no_deep_supervision": ["train.weighting=final_only"], "loop_lora8": ["model.lora_rank=8"],
                "fixed_2plus2": ["model.prelude_layers=2", "model.coda_layers=2"]}
    for seed in args.seeds:
        for name, overrides in variants.items():
            output = f"{args.root}/{name}_seed{seed}"
            command = ["python", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=4", "-m", "loopskip.train", "--config", args.stage1_config,
                       f"seed={seed}", f"output={output}", *overrides]
            jobs.append({"stage": "backbone", "name": name, "seed": seed, "command": shlex.join(command), "output": output})
    for family, mode, gears in [("2d", "2d", "[0,1,2,3,4,5,6]"), ("1d", "1d", "[0,1,2,3,4,5,6]"),
                                ("skip_only", "2d", "[0,1,2,3]"), ("loop_only", "2d", "[3,4,5,6]")]:
        for epsilon in (.001, .003, .01, .03, .1):
            jobs.append({"stage": "router", "name": family, "epsilon": epsilon,
                         "command": shlex.join(["python", "-m", "loopskip.train_router", "--config", args.stage2_config,
                                                f"router.mode={mode}", f"router.allowed_gears={gears}", f"epsilon_start={epsilon}", f"epsilon_end={epsilon}",
                                                f"output={args.root}/router_{family}_eps{epsilon}"]),
                         "requires": "Set data.train/data.val to matching trajectory-split oracle caches and match backbone dimensions"})
    payload = {"jobs": jobs, "evaluation": {"gears": list(range(7)), "flow_steps": [1, 2, 4], "episodes_per_task": 50,
                                             "paired_episode_seeds": True, "latency_batch_size": 1,
                                             "groups": ["easy", "hard"], "do_not_claim": "Oracle agreement is not task success; selected depth is not measured FLOPs"}}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print(args.output)


if __name__ == "__main__":
    main()

