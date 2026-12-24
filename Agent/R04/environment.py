"""Record package metadata without touching CUDA contexts."""
import importlib.metadata as md,json,platform,sys,os
from pathlib import Path
R=Path(__file__).resolve().parent
modules={p.metadata['Name']:p.version for p in md.distributions() if p.metadata.get('Name')}
r=dict(executable=sys.executable,python=sys.version,platform=platform.platform(),env=Path(sys.prefix).name,
       nvidia=Path('/proc/driver/nvidia/version').read_text(),packages=modules)
(R/'raw'/('env_'+r['env']+'.json')).write_text(json.dumps(r,indent=2,sort_keys=True,ensure_ascii=False))
print(r['env'],sys.version.split()[0],modules.get('torch'),modules.get('numpy'))
