"""Threaded batches containing cache hits, duplicate episodes, sparse misses and an invalid future."""
from concurrent.futures import ThreadPoolExecutor
from domain_cache import Dataset,read_many,compare_samples,planned,OUT,signature,put
def main():
    ds=Dataset();rows,_=planned(ds)
    items=[(int(r['episode']),int(r['t'])) for r in rows[:7]]+[(0,0),(50,140),(23,1),(23,1),(0,0),(1500,12)]
    ref=ds.read_many(items)
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs=[executor.submit(read_many,ds,items) for _ in range(6)]
        for j in jobs:compare_samples(ref,j.result())
    report=dict(passed=True,batches=len(jobs),windows_per_batch=len(items),threads=2,key=signature())
    put(OUT/'checks/frame_thread_test.json',report)
    print(report,flush=True)
if __name__=='__main__':main()
