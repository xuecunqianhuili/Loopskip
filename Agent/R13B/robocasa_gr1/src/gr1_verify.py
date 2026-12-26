"""Revalidate the fixed manifest and the corpus/vector/alignment signatures."""
from pathlib import Path
import hashlib
import numpy as np
from gr1_common import dump, BASE, META, REV, ROOT, verify_bytes, ThreadPoolExecutor, log, json
from gr1_audit import sha, RESULT, VECTORS, JOURNAL, SUBSET, CORPUS

def check(row):
    path=ROOT/row['path']
    if not verify_bytes(path.read_bytes(),row):
        raise ValueError(row['path'])
    return row['size']

def verify():
    data=json.loads(RESULT.read_bytes())
    assert data['passed'] and data['revision']==REV
    assert data['verified']==json.loads(CORPUS.read_bytes())
    assert data['verified']['manifest_sha256']==sha(META/'manifest.json')
    for name,path in [('state_action_vectors',VECTORS),('journal',JOURNAL),
                      ('index',BASE/'plans/index.json'),('prompt_id',BASE/'plans/prompt_id.npy'),
                      ('dataset',BASE/'src/domain_data.py'),('sample',SUBSET)]:
        assert sha(path)==data[name+'_sha256'],path
    samples=json.loads(SUBSET.read_bytes())
    index=json.loads((BASE/'plans/index.json').read_bytes())
    offsets=np.cumsum([0]+index['lengths'])
    vectors=np.load(VECTORS,mmap_mode='r',allow_pickle=False)
    prompt_ids=np.load(BASE/'plans/prompt_id.npy',mmap_mode='r',allow_pickle=False)
    assert vectors.shape==(6020058,2,29) and vectors.dtype==np.float32
    verified=0
    for episode in samples['episodes']:
        i=episode['episode']
        begin,end=offsets[i:i+2]
        assert end-begin==episode['length']
        for claim in episode['checks']:
            t=begin+claim['t']
            selected=np.minimum(t+np.arange(32),end-1)
            assert prompt_ids[t]==claim['prompt_id']
            assert hashlib.sha256(vectors[t,0].tobytes()).hexdigest()==claim['state_sha256']
            assert hashlib.sha256(vectors[selected,1].tobytes()).hexdigest()==claim['action_sha256']
            verified+=1
    assert verified==samples['count']==360
    rows=json.loads((META/'manifest.json').read_bytes())['files']
    with ThreadPoolExecutor(3) as pool:
        size=sum(pool.map(check,rows))
    assert len(rows)==data['verified']['files']==48120
    assert size==data['verified']['bytes']==42023804165
    dump(BASE/'checks/gr1_reverified.json',dict(passed=True,revision=REV,files=len(rows),bytes=size,
        reread_vector_windows=verified,receipt_sha256=sha(RESULT),checker_sha256=sha(Path(__file__))))
    log('PASS',REV,len(rows),size,verified)

if __name__=='__main__':verify()
