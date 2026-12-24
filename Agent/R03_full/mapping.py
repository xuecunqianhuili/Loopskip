import json, pathlib, sys
R=pathlib.Path(__file__).resolve().parent
ref={}
for f in sorted((R.parent/'FullEval/raw').glob('smoke_?.json')):
    d=json.loads(f.read_text())
    i=d['physical']
    assert d['gl_uuid']==d['cuda_uuid']
    ref[i]={'visible':'GPU-'+d['cuda_uuid'],'egl':d['egl'],'pci':d['pci']}
assert list(ref)==[0,1,2,4,5,6]
actual=json.loads((R/'raw/devices.json').read_text())
for g,d in ref.items():
    assert d['visible']==actual[str(g)]['visible'] and d['pci']==actual[str(g)]['pci']
    d['egl']=actual[str(g)]['egl']
if __name__=='__main__':
    if len(sys.argv)==1: print(json.dumps(ref,indent=2))
    else:
        d=ref[int(sys.argv[1])]
        assert d['visible'] in (pathlib.Path('/proc/driver/nvidia/gpus')/d['pci']/'information').read_text()
        print(d['visible'],d['egl'])
