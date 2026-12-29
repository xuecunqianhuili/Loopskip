"""Pin the original trace collector, isolating this simulator child's scratch root."""
import os,sys,runpy
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base.parent/'R20/src'))
import simfinger20
assert Path(os.environ['OUT']).resolve().is_relative_to(base/'tmp')
simfinger20.ROOT=base
runpy.run_path(str(base.parent/'R20/src/simbridge20.py'),run_name='__main__')
