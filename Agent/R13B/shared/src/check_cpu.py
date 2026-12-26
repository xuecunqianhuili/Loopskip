"""Independent, non-training checks before allocation. Does not grant a GPU gate."""
from engine13 import *
from pack13 import readpacket,scale_ids,promptmap
from text13 import offsets
def verify():
    rows=windows()
    raw=readpacket(-1)
    ids=scale_ids()
    assert np.array_equal(rows[ids]['future'],np.ones(len(ids),bool))
    assert len(np.unique(ids))==len(ids)==spec()['rms']
    assert np.all(rows['valid']>0) and np.all(rows['valid']<=32)
    assert spec()['positions']==END*GB and np.all(rows['main_seed']!=rows['aux_seed'])
    assert int(np.unique(np.load(P/'anchors.npy')).size)==spec()['unique']
    assert np.array_equal((rows['valid']>E),rows['future'])
    assert (rows['sc'].reshape(END,GB).sum(1)==32).all()
    assert (offsets()[promptmap()]>=0).all()
    state=normalizers()['state'].forward(torch.from_numpy(raw['state']))
    actions=normalizers()['action'].forward(torch.from_numpy(raw['action']))
    assert actions.shape==(GB,32,DIM) and state.reshape(GB,-1).shape==(GB,DIM)
    assert torch.isfinite(actions).all() and torch.isfinite(state).all()
    lr={str(i):rates(i) for i in [1,200,6510,6511,10850]}
    assert rates(200)==[5.e-5,3.e-4] and rates(6511)==rates(END)==[5.e-6,3.e-5]
    p=D/'tmp'/f'trial-{os.getpid()}.pt'
    # Include Adam-style integer keys, tensors, dicts, RNG tuples and Parameters in the readback.
    dummy=[torch.nn.Parameter(torch.zeros((2,3))),{'state':{0:torch.rand(3)},'rng':np.random.get_state()}]
    receipt=publish(p,dummy)
    assert receipt['state']==hashstate(checked(p,True))
    p.unlink();p.with_suffix('.ok').unlink()
    own=dict(domain=BENCH,device='cpu',phase='pre-gate',passed=True,positions=len(rows),future=int(rows['future'].sum()),rms=len(ids),steps=lr,
          example=dict(input_sha=tensor_hash(state),action_sha=tensor_hash(actions),image_sha=tensor_hash(torch.from_numpy(raw['image'])),
             state_shape=list(state.shape),action_shape=list(actions.shape),image_shape=list(raw['image'].shape)))
    print(own);write(C/'cpu.json',own,True)
if __name__=='__main__':verify()
