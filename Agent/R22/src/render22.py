"""Unscored per-UUID simulator verification on the isolated R20 engineering stream."""
from common22 import *
import sim22 as s
import sim20 as r
import numpy as np

def pins(dev):
    return dict(uuid=dev['uuid'],protocol=protocol(),bridge=sha('src/bridge22.py'),
                script=sha(__file__),simulation=sha(s.__file__),source=sha(r.out(r.roots(0,'engineering')[0],'mother')))

def receipt(dev):
    return 'checks/render/'+str(dev['id'])+'-'+sig(pins(dev))+'.json'

def passed(dev):
    p=get(receipt(dev))
    return p.get('status')=='PASS' and p.get('pins')==pins(dev) and p['steps']==720

def verify(dev):
    from worker import native,describe
    i=dev['id']
    if passed(dev):return
    row=r.roots(0,'engineering')[0]
    mom=signed(r.out(row,'mother'))
    t=r.retrace(mom)
    arch=r.C/'archive'/(mom['archive']+'.npz')
    check(sha(arch)==mom['archive'],'archive')
    with np.load(arch,allow_pickle=False) as f:
        cmds={k[4:]:f[k] for k in f.files if k.startswith('cmd/')}
    with s.stream(dev,[row]) as (link,temp):
        for n in range(61):
            tag,idx,sent,*args=r.recv(link)
            check(idx==row['ordinal'] and len(sent)==(12 if n else 0),'control clock')
            for j,(k,v) in enumerate(sent):
                check(k==idx and v.tobytes()==expected[j].tobytes(),'controller')
            if n==60:
                check(tag=='commit' and args==[mom['success'],720,'horizon'],'commit')
                tr=read(temp/'checks'/f'trace-{idx}.json')
                check(all(tr[k]==t[k] for k in ('controls','plans','poses','mode','cell','trial','steps')),'renderer replay')
                link.send('ack')
                break
            check(tag=='plan','boundary')
            obs,text,meta=args
            p=mom['plans'][n]
            check(meta.pop('witness')==p['witness'] and describe('gr1',obs)==p['raw_sha256'],'replay state')
            if not n:
                scene=r.scene(row,obs,text,meta)
                check(sig(scene)==mom['scene_digest'],'scene replay')
            cmd={k:v[n] for k,v in cmds.items()}
            expected=native('gr1',cmd,scene)
            link.send(cmd)
        check(r.recv(link)==('done',),'extra')
    save(s.tracefile(sig(tr)),tr)
    put(receipt(dev),dict(status='PASS',pins=pins(dev),pid=os.getpid(),steps=720,
         observations=60,mode='engineering archived commands only',policy_calls=0,trace=sig(tr),created=time.time()),True)

if __name__=='__main__':
    import capacity22
    dev=DEV[int(sys.argv[1])]
    with lock('gpu-'+dev['uuid']) as ok:
        check(ok,'R22 GPU busy')
        check(os.environ['CUDA_VISIBLE_DEVICES']==dev['uuid'],'device binding')
        for _ in range(3):
            snap=capacity22.snapshot()[dev['id']]
            print('admit',snap)
            check(snap['usable']>=2600 ,'headroom')
            time.sleep(2)
        verify(dev)
        print('PASS GR1 render/replay',dev['uuid'])
