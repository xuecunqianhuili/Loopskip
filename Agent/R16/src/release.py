import sys,os
from common import digest,save
from pathlib import Path
unit,*files=sys.argv[1:]
assert files
for f in files:
    if f.endswith('.py'):compile(Path(f).read_text(),f,'exec')
d={k:digest(k) for k in files}
save('plans/'+unit+'.release',d)
print(d)
