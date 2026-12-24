"""Extract a compact signed I/O example, without any episode label."""
from pathlib import Path
from ledger import OUT, load, seal, logid, rowfile
import sys

def extract(sig, cell=0, route='C'):
    root = OUT/'checks/gr1'/sig
    scene = load(OUT/'plans/gr1'/sig/'selftest'/(logid(cell,0)+'.json'))
    step = load(root/'step0'/f'{cell}.json')
    cold = load(rowfile(root,route,cell,0,1))
    if not step['proof']['byte_equal'] or step['trial']!=cold['trial'] or cold['route']!=route:
        raise ValueError('mismatched signed inputs')
    ref = step['proof']['paths'][route]
    if ref['io']['command']!=cold['plans'][0]['io']['command']:
        raise ValueError('first command mismatch')
    stages = ['prompt','text','text_mask','prepared_image','state','proprio','noise','normalized','physical']
    evidence = dict(scope='selftest first request only',signature=sig,route=route,
                    trial=step['trial'],scene=scene,io=ref['io'],
                    policy={key:ref['evidence'][key] for key in stages},
                    first_robosuite_env_step=cold['commands'][0],proof_sha256=ref['trace_sha256'])
    dest = OUT/'review'/f'gr1_io_{sig}.json'
    seal(dest,evidence)
    print(dest)

if __name__=='__main__':extract(sys.argv[1])
