from pathlib import Path
import time
from common import read
def main(c,future):
    s=c.sup
    s.release('fitplan')
    c.run('fit_rule',['src/fit17.py','plan'])
    s.release('official')
    if not Path('checks/official_fingerprints.json').exists():
        c.run('isolation',['src/official17.py'])
    assert read('checks/official_fingerprints.json')['count']==2000
    s.progress(official_fingerprints=2000,detail='官方初态指纹隔离已完成，准备原生随机根')
    s.beat()
    future.result()
    s.update(initialization='MJCF fixture roots restored before each native BDDL sample')
    s.release('roots')
    c.run('root_smoke',['src/roots17.py','smoke'])
    s.phase('ROOTS','原生随机放置与三集合排重，隔离工程波并行')
    import concurrent.futures
    def roots():
        if not Path('checks/disjoint.json').exists():
            c.run('roots',['src/roots17.py','build','--workers','8'])
        c.run('disjoint',['src/roots17.py','verify'])
        s.progress(roots=2560)
    worker=concurrent.futures.ThreadPoolExecutor(max_workers=1)
    f=worker.submit(roots)
    while not f.done() or not Path('plans/collection.release').exists():
        if f.done():f.result()
        n=sum(1 for d in ['train','dev'] for _ in Path('checkpoints/roots',d).glob('*.json'))
        if n>s.S['roots']:s.progress(roots=n)
        if Path('plans/collection.release').exists():break
        time.sleep(3)
    def native():
        s.release('native')
        c.run('native_reset',['src/native_check17.py','--workers','2'])
        assert read('checks/native_reset.json')['status']=='PASS'
        s.progress(native_reset='PASS')
    tests=concurrent.futures.ThreadPoolExecutor(max_workers=1).submit(native)
    s.release('collection')
    import dispatch17
    dispatch17.main(c,f,tests)
