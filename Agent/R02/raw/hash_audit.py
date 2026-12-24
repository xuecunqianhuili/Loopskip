"""Read-only verifier of existing Object/Long t0 i20 reset checks. No simulator or policy."""
from pathlib import Path
from hashlib import sha256
import sqlite3
import zipfile
import pickletools
import json
import numpy as np

RAW = Path(__file__).resolve().parent
ROOT = RAW.parents[2]
H05 = ROOT/'experiments/2026-12-15/05-ten-hour'
CHECK = RAW/'reset_checks'


def history(suite, tag):
    if tag == '05':
        db_dir = H05/'runs/harness/joint_n2'/suite/'task00'
        export = H05/'outputs/joint_n2'/suite/'task00.json'
    else:
        name = f'loopedwam_e_ka{tag}_n2'
        db_dir = ROOT/'outputs/wam_runs/harness'/name/suite/'task00'
        export = ROOT/'results/libero/baselines'/name/suite/'task0.json'
    db, = db_dir.glob('recording-*.sqlite')
    assert not Path(str(db)+'-wal').exists()
    with sqlite3.connect(f'file:{db}?mode=ro&immutable=1',uri=True) as con:
        con.row_factory = sqlite3.Row
        records = list(con.execute("select rowid,* from episode_results order by rowid"))
    assert [r['episode_id'] for r in records] == list(range(5 if tag == '05' else 50))
    assert len({r['sid'] for r in records}) == 1
    hashes = [json.loads(r['metrics'])['initial_state_sha256'] for r in records]
    episodes = sorted(json.loads(export.read_text())['episodes'], key=lambda r:r['episode'])
    assert hashes == [r['initial_state_sha256'] for r in episodes]
    meta = dict(db=str(db.relative_to(ROOT)), export=str(export.relative_to(ROOT)),
                sid=records[0]['sid'], first=0, last=len(hashes)-1)
    if len(hashes)>20:
        meta.update(rowid20=records[20]['rowid'], eid20=records[20]['eid'], sha20=hashes[20])
    return hashes,meta


def reset(suite,init,mode):
    source = sorted(CHECK.glob(f'{suite}_t0_i{init}_{mode}_*.npz'))[0]
    with np.load(source, allow_pickle=False) as f:
        tr, m = f['trajectory'], json.loads(str(f['meta']))
    assert m['init']==init and m['suite']==suite and m['task']==0 and m['mode']==mode
    assert len(tr)==31 and tr.dtype==np.float64
    assert sha256(tr[0].tobytes()).hexdigest()==m['source']==m['first_sha']
    assert sha256(tr[-1].tobytes()).hexdigest()==m['final']
    return tr, dict(m, file=source.name)


def audit(suite,n_movable,pattern):
    h,ref = {},{}
    for tag in ('4','1','05'):
        h[tag],ref[tag] = history(suite,tag)
    assert h['4']==h['1'] and h['4'][:5]==h['05']
    init, = (ROOT/'simulator/LIBERO/libero/libero/init_files'/suite).glob(pattern)
    assert (RAW.parent/'work'/init.relative_to(ROOT)).samefile(init)
    cold,m_cold = reset(suite,20,'cold')
    # Inspect the known 50-row NumPy payload without executing serialized objects.
    with zipfile.ZipFile(init) as z:
        payload = z.read('archive/data.pkl')
    raw, = (v.encode("latin1") for op,v,_ in pickletools.genops(payload)
            if op.name=="BINUNICODE" and len(v)==50*cold.shape[1]*8)
    rows = np.frombuffer(raw,dtype="<f8").reshape(50,-1)
    matched = []
    for ix in range(21):
        seq,m_seq = reset(suite,ix,'sequence')
        assert rows[ix].tobytes()==seq[0].tobytes()
        assert m_seq['reference']==h['4'][ix]
        if m_seq['final']==h['4'][ix]:
            matched.append(ix)
    assert cold[0].tobytes()==seq[0].tobytes()
    assert cold.shape==(31,1+2*9+13*n_movable)
    d = abs(cold-seq)
    v = 1+9+7*n_movable
    subsets = dict(robot_qpos=d[:,1:10],object_qpos=d[:,10:v],robot_qvel=d[:,v:v+9],object_qvel=d[:,v+9:])
    traced = {}
    for path in sorted((RAW/'bench/main00/traces').glob('*.plans.jsonl')):
        with path.open() as stream:
            line = stream.readline()
        if not line.endswith('\n'):
            continue
        p = json.loads(line)
        if p['policy'] in ('A','G6') and p['name']==f"{p['policy']}_{suite}_t00_i20":
            assert p['physical_step']==0
            assert p['image']==m_cold['pixel'] and p['states']==m_cold['state']
            traced[p['policy']] = dict(file=path.name, image=p['image'], noise=p['noise_sha256'])
    assert set(traced)=={'A','G6'}
    return dict(history=ref, file=str(init.relative_to(ROOT)), sha256=sha256(init.read_bytes()).hexdigest(),
                pruned_init_source_rows_verified=list(range(21)),ordered_matching_episodes=matched,cold=m_cold,sequence=m_seq, first_plan_matches_cold=traced,
                max_abs_by_noop=d.max(axis=1).tolist(), max_abs_by_field={k:float(v.max()) for k,v in subsets.items()},
                argmax_noop_and_flat_index=list(map(int,np.unravel_index(d.argmax(),d.shape))),
                final_pixel_sha_equal=m_cold['pixel']==m_seq['pixel'],
                final_8_state_max_abs=float(max(abs(np.array(m_cold['state'])-np.array(m_seq['state'])))),
                final_raw_sha_equal=m_cold['final']==m_seq['final'])


if __name__=='__main__':
    print(json.dumps(dict(libero_object=audit('libero_object',7,'pick_up_the_alphabet_soup*.pruned_init'),
                          libero_10=audit('libero_10',8,'LIVING_ROOM_SCENE2*alphabet_soup*.pruned_init')),indent=2))
