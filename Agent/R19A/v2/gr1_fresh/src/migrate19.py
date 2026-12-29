"""Resume an interrupted per-device admission without reissuing a completed gate."""
from request19 import *
def resume(j):
    d=j['domain']
    uid=os.environ['CUDA_VISIBLE_DEVICES']
    check(os.environ.get('R19A_LEASE') and j['stage']=='gate' and torch.cuda.device_count()==1,'lease')
    check('GPU-'+str(torch.cuda.get_device_properties(0).uuid)==uid,'hardware')
    dev=next(x for x in read(R13/'checks/devices.json') if x['uuid']==uid)
    folder=A/'checks'/d
    g=read(folder/'gates'/(uid+'.json'))
    check(g['device']==dev and g['status']=='PASS' and g['code']==e.binding(d,'F60')['code']
          and g['weight']==model(d) and g['protocol_sha256']==sha(e.protocol(d)),'fresh admission')
    if d==e.T:e.dev200.envelope(j)
    eng=Engine(d)
    try:
        if d==e.T:
            for t in g['tests']:
                cell,i=map(int,t['id'].split('-'))
                item=e.get_input(d,dev,cell,i)
                check(t['scene']==item['scene_sha256'] and t['test']==eng.gate(item['obs'],item['text']),'T replay')
        if not (folder/'gate.json').exists():write(folder/'gate.json',g,seal=True)
        migration(d,dev,eng,d==e.T)
    finally:eng.close()
if __name__=='__main__':resume(json.loads(sys.argv[1]))
