"""Verify original prepared single-frame cache and its metadata, plus the encoder files."""
from pathlib import Path
import time
from common import R08, C, DATA, STATS, VAE, OFFICIAL_STATS_SHA, read, digest, save

def scan():
    tic = time.monotonic()
    pointers = read(R08/'checks/cache_hashes.json')
    hashes = {}
    assert pointers[str(DATA/'observations/latents.uint16')] == '965eb3069b92f48399dc268ccd85a5f0f61c5c64b427bde63fc1fc5c6b233826'
    assert pointers[str(VAE)] == '38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981'
    for k,v in {**pointers, str(STATS):OFFICIAL_STATS_SHA}.items():
        file = Path(k).resolve()
        if str(file) in hashes:
            assert hashes[str(file)] == v
            continue
        if file.stat().st_size > 2**28:
            print("Hashing",file,flush=True)
        value = digest(file)
        assert value == v, (file, value, v)
        hashes[str(file)] = value
    assert len(pointers) >= 51
    assert read(STATS) == read(DATA/'dataset_stats.json')
    assert digest(DATA/'windows.npz') == read(R08/'checks/inputs.json')['windows_sha256']
    out = dict(status='PASS', r08_reference=digest(R08/'checks/cache_hashes.json'),
               seconds=time.monotonic()-tic, sha256=hashes)
    save(C/'future_sources.json',out)
    print('R08 sources verified',len(hashes),out['seconds'])
    return out

if __name__=='__main__':
    scan()
