from importlib import metadata as md
from pathlib import Path
import json
R=Path(__file__).resolve().parent
base=json.loads((R/'raw/env_easywam.json').read_text())['packages']
actual={p.metadata['Name']:p.version for p in md.distributions() if p.metadata.get('Name')}
assert all(actual.get(k)==v for k,v in base.items())
extra={k:v for k,v in actual.items() if k not in base}
expected=R/'raw/harness_dependencies.json'
if expected.exists():assert json.loads(expected.read_text())==extra
else:expected.write_text(json.dumps(extra,indent=2,sort_keys=True))
print('Runtime dependency versions',extra)
