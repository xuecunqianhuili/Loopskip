import json, pathlib, sys
R=pathlib.Path(__file__).resolve().parent
ref={int(g):v for g,v in json.loads((R/'raw/devices.json').read_text()).items()}
assert set(ref)==set(range(8))
if __name__=='__main__':
    if len(sys.argv)==1: print(json.dumps(ref,indent=2))
    else:
        assert int(sys.argv[1]) in range(7)
        d=ref[int(sys.argv[1])]
        assert d['visible'] in (pathlib.Path('/proc/driver/nvidia/gpus')/d['pci']/'information').read_text()
        print(d['visible'],d['egl'])
