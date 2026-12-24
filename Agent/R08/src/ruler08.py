"""Run the official fixed-slot standard twice before committing to the long run."""
from matrix08 import run,compare_rulers,RULERS
from common import C, read
from records08 import collect
if __name__=='__main__':
    assert read(C/'checkpoint_gate.json')['status']=='PASS'
    for case in RULERS:
        run(case)
    compare_rulers()
    for case in RULERS:
        collect(case,{},None)
