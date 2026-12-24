"""Validate cross-card train predictions on an existing batch before accepting new work."""
from offmatrix import *
import offrun,sys
if __name__=='__main__':
    i=int(sys.argv[1])
    with mutex(f'runtime/gpu{i}.lock'):
        plan,batch=inputmeta()
        checked=load('core',0,plan,batch,digest('plans/off_core.json'))
        original=offrun.writer
        # One independent pass over the saved batch, with commits disabled.
        complete=offrun.completed
        reference=filename('core',0)
        assert reference.is_file()
        class ValidationComplete(Exception):pass
        def noop(group,j,**d):
            assert j==0 and group=='core'
            for k,x in d.items():
                x=np.asarray(x)
                assert x.dtype==checked[k].dtype and x.shape==checked[k].shape and x.tobytes()==checked[k].tobytes(),k
            event('cross_card',gpu=i,uuid=offrun.MAP[i]['visible'],paths=len(d['route']),batch=j,sha256=digest(reference),verified=True)
            print('Cross-card validation passed',i,digest(reference),flush=True)
            raise ValidationComplete()
        offrun.writer=noop
        offrun.filename=lambda group,j: OUT/'cache/off/no-output'
        try:offrun.run(i,'core',False)
        except ValidationComplete:pass
        else:raise RuntimeError('cross-card check did not execute')
