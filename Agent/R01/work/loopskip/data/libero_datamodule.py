import os
import sys
from pathlib import Path

import yaml

from loopskip.upstream import ROOT


def benchmark_module():
    source = ROOT / "simulator/LIBERO"
    base = source / "libero/libero"
    config = ROOT / "outputs/libero_config"
    config.mkdir(parents=True, exist_ok=True)
    paths = dict(benchmark_root=base, assets=base / "assets", bddl_files=base / "bddl_files",
                 init_states=base / "init_files", datasets=ROOT / "simulator/datasets/libero_hdf5")
    destination = config / "config.yaml"
    temporary = config / f"{os.getpid()}.yaml"
    temporary.write_text(yaml.safe_dump({key: str(path) for key, path in paths.items()}))
    temporary.replace(destination)
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from libero.libero import benchmark

    return benchmark


def tasks(suites, selection):
    benchmark = benchmark_module()
    result = []
    for suite in suites:
        benchmark_suite = benchmark.get_benchmark(suite)()
        for index in range(benchmark_suite.get_num_tasks()):
            task = benchmark_suite.get_task(index)
            if selection and task.name not in selection:
                continue
            result.append(dict(name=task.name, suite=suite, index=index, language=task.language,
                               file=str(Path(benchmark_suite.get_task_demonstration(index))),
                               keys=["ee_states", "gripper_states"], grip="gripper_states",
                               cameras=["agentview_rgb", "eye_in_hand_rgb"],
                               limit=700 if suite == "libero_10" else 400))
    if not result or (selection and set(selection) != {task["name"] for task in result}):
        raise ValueError(f"Unknown LIBERO task in {selection}")
    return result
