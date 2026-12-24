"""Verify the public task order, cached prompts, scene files and official initialization counts on CPU."""

from common import DATA, OUT, SUITES, digest, read, save
from pathlib import Path
import torch
from loopedwam.data.text import DEFAULT_PROMPT
from libero.libero import benchmark, get_libero_path


def main():
    table = []
    prompts = read(DATA / "prompts.json")
    for suite in SUITES:
        bench = benchmark.get_benchmark_dict()[suite]()
        for i in range(10):
            task = bench.get_task(i)
            desc = DEFAULT_PROMPT.format(task=task.language)
            prompt_idx = prompts.index(desc)
            init = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
            spec = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            states = torch.load(init, map_location="cpu", weights_only=False)
            assert len(states) >= 50 and spec.is_file()
            table.append(
                dict(
                    suite=suite,
                    task=i,
                    language=task.language,
                    prompt_id=prompt_idx,
                    bddl_sha256=digest(spec),
                    init_sha256=digest(init),
                    count=len(states),
                )
            )
    assert len(table) == 40 and sorted(r["prompt_id"] for r in table) == list(range(40))
    assert not torch.cuda.is_initialized()
    save(OUT / "checks/task_inputs.json", dict(status="PASS", tasks=table, episodes_launched=0))


if __name__ == "__main__":
    main()
