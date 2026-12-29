"""CPU replay of the accepted R19A GR1 ledger. Default mode never writes files."""
import argparse
import hashlib
import json
import math
import multiprocessing
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

W = Path(__file__).resolve().parents[1]
G = W.parent / 'R19A/v2/gr1_fresh'
R = G / 'results/robocasa_gr1'
CHECK = G / 'checks/robocasa_gr1'
CASES = {'P': 'P42', 'B': 'BS2-42'}
SLOTS = {'P': [[0,1,2,*range(21,30)], list(range(30))],
         'B': [[*range(6),*range(21,30)], [0,1,2,*range(6,30)]]}
PHYS = [0,1,2] + list(range(3,9))*4 + [9,10,11]
CLOSURE = '88623e2e941c26c34e77410d2bd49aaee9fbf69d6763919e8610d7e8f2498ed7'
POLICY = '1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932'
STATS = '4c5e6d8b68c947665b0729cb7de3eaf7472f815e83428bc86ede5eeb7474c544'
NOISE = '599d51b02b59851a5b56d53ab1d5f6d4527e087e7302fc4d11468b919a6737ba'
OUT = W/'results/history.jsonl'
SUMMARY = W/'checks/history.json'

def require(ok, *msg):
    if not ok:
        raise ValueError(' '.join(map(str, msg)))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def canonical(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(',',':')).encode()

def sig(obj):
    return sha(canonical(obj))

def unseal(buf, where, expected=None):
    obj = json.loads(buf)
    check = sig(obj['data'])
    require(check == obj['sha256'] and (not expected or check == expected), where, 'data signature')
    return obj['data']

def signed(path, expected=None):
    return unseal(Path(path).read_bytes(), path, expected)

def read(path):
    return json.loads(Path(path).read_bytes())

def pinned(obj, expected=None):
    path = Path(obj['path'])
    require((not expected or path == expected) and obj['sha256'] == digest(path), path, 'file hash')
    return path

def index(path):
    rows = [json.loads(x) for x in path.read_bytes().splitlines()]
    by = {r['id']:r for r in rows}
    require(len(rows) == len(by) == len({r['pairing_key'] for r in rows}) == 1200, path, 'unique keys')
    return by

def atomic(path, buf):
    require(path in (OUT, SUMMARY) and path.resolve().is_relative_to(W), path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='history.', delete=False) as f:
        try:
            f.write(buf)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
            fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            Path(f.name).unlink(missing_ok=True)

def metadata():
    closure = R/'closed_loop.acceptance.json'
    require(digest(closure) == CLOSURE, 'gr1_fresh closure file')
    accept = signed(closure)
    require(accept['status'] == 'ACCEPTED' and accept['campaign'] == 'gr1_fresh' and
            accept['domain'] == 'robocasa_gr1' and accept['scope'] == 'closed_loop_only' and
            (accept['matched'], accept['new'], accept['reused']) == (1200,4800,0), closure)
    proto = read(pinned(accept['protocol'], G/'robocasa_gr1/protocol.json'))
    release = signed(pinned(accept['release'], G/'control/RELEASE.json'))
    require((release['status'], release['mode'], release['campaign'], release['carry_scores']) ==
            ('READY','fast','gr1_fresh',0) and release['protocol'] == accept['protocol']['sha256'], 'release')
    require(all(digest(G/'src'/k) == v for k,v in release['code'].items()), 'release code')
    require((proto['status'],proto['B'],proto['E'],proto['H'],proto['N'],proto['Kv'],proto['d'],
            proto['tasks'],proto['episodes_per_task'],proto['max_steps'],proto['env_seed'],proto['noise_seed'],
            proto['noise']['sha256']) == ('READY',1,12,32,2,4,.5,24,50,720,0,42,NOISE), 'protocol')
    weights = read(G/'signatures/weights.json')['domains']['robocasa_gr1']
    base = W.parent/'R13A/weights/robocasa_gr1/LoopedWAM-E'
    require(weights == release['weight'] == dict(checkpoint=str(base/'policy.pt'),checkpoint_sha256=POLICY,
            stats=str(base/'dataset_stats.json'),stats_sha256=STATS), 'official E')
    require(digest(weights['checkpoint']) == POLICY and digest(weights['stats']) == STATS, 'weight files')
    layout = signed(pinned(proto['layout']))
    reset = signed(pinned(proto['reset_manifest']))
    states = read(pinned(proto['initial_states']))
    require(release['layout'] == proto['layout'] and reset['layout'] == sig(layout) and
            len(reset['reset']) == len(states) == len(layout) == 1200, 'reset layout')
    byid = index(pinned(accept['files']['paired.jsonl'], R/'paired.jsonl'))
    cases, manifests, index_files = {}, {}, {}
    for name, case in CASES.items():
        directory = R/case
        ok = read(pinned(accept['cases'][case], directory/'acceptance.json'))
        seal = ok.pop('signature_sha256')
        require(seal == sig(ok) and ok['status'] == 'ACCEPTED' and ok['case'] == case and
                ok['weight'] == weights and ok['protocol'] == accept['protocol'] and
                ok['method'] == 'E-'+case and ok['new'] == ok['valid'] == ok['denominator'] == 1200
                and not ok['reused'], case, 'case acceptance')
        manifest = read(directory/'signature.json')
        require(manifest == dict(split=None, original=None, domain='robocasa_gr1', case=case,
                route='E-'+case, weight=weights, protocol=release['protocol'], N=2,H=32,B=1,d=.5,
                code={k:release['code'][k] for k in ('paths19.py','service19.py','episodes19.py')}), case, 'manifest')
        manifests[name] = sig(manifest)
        index_files[name] = ok['episodes']
        cases[name] = index(pinned(ok['episodes'], directory/'episodes.jsonl'))
        require(cases[name].keys() == byid.keys() and ok['successes'] == sum(x['success'] for x in cases[name].values()),
                case, 'accepted keys')
    gates = {}
    for dev in proto['approved_devices']:
        uuid = dev['uuid']
        gate = read(CHECK/'gates'/(uuid+'.json'))
        require(gate['status'] == 'PASS' and gate['device'] == dev and gate['weight'] == weights and
                gate['protocol_sha256'] == release['protocol'] and gate['noise'] == NOISE and
                gate['code'] == manifest['code'] and gate['tests'], uuid, 'gate')
        for example in gate['tests']:
            for name, case in CASES.items():
                execution = example['test']['paths'][case]
                evidence = execution['evidence']
                require(example['scored'] is False and execution['spec']['visual_slots'] == SLOTS[name] and
                    execution['spec']['core_calls'] == [5]*6 and execution['byte_equal'] and
                    evidence['real_reads'] == [[[s,PHYS[s]] for s in step] for step in SLOTS[name]] and
                    evidence['prefills'] == 1 and evidence['schedule'] == dict(times=[1000,500],deltas=[-.5,-.5]),
                    uuid, case, 'slot evidence')
        gates[uuid] = gate
    lanes = {}
    for token in {r['server_nonce'] for group in cases.values() for r in group.values()}:
        lane = signed(CHECK/'lanes'/(token+'.json'), token)
        gate = gates[lane['uid']]
        require(lane['release'] == sig(release) and lane['B'] == 1 and lane['mode'] == 'fast' and
                lane['code'] == release['code'] and lane['gate'] == sig(gate) and
                lane['remote'] != lane['resident'], token, 'deployment')
        for i, job in enumerate(lane['items']):
            require(lane['tests'][str(i)] == [sig(sample['test']['paths'][job['case']]['io'])
                for sample in gate['tests']], token, 'lane input')
        lanes[token] = lane
    raw = dict(root=str(G), accepted_sha256=CLOSURE, env_sha256=digest(G/'env.sh'),
        weights_sha256=digest(G/'signatures/weights.json'), weights=weights, protocol=accept['protocol'],
        release=accept['release'], accepted_cases={k:accept['cases'][v] for k,v in CASES.items()},
        episodes=index_files, manifest_digests=manifests, slots=SLOTS, code=release['code'],
        paired=accept['files']['paired.jsonl'], layout=proto['layout'], reset=proto['reset_manifest'],
        initial_states=proto['initial_states'], verified_lane_receipts=len(lanes), gates={k:sig(v) for k,v in gates.items()})
    return locals()

def initial(i):
    m = _META
    cell, trial = divmod(i,50)
    key = f'{cell:03}-{trial:03}'
    layout = m['layout'][i]
    require((layout['cell'],layout['trial'],layout['valid_ordinal'],layout['env_seed'],layout['condition'],
        layout['noise_seed'],layout['slot'],layout['B'],layout['limit']) == (cell,trial,trial,0,'tabletop',42,0,1,720), key, 'layout')
    state = m['states'][i]
    scene_file = R/'scenes'/(key+'.json')
    scene = signed(scene_file)
    fingerprint = sig(scene)
    fields = scene['fields'].copy()
    rgb = fields.pop('video.ego_view')
    nonimage = {k:v for k,v in scene.items() if k not in ('frame_evidence','initial_obs')}
    nonimage['fields'] = fields
    require(state['id'] == key and state['task'] == layout['task'] and state['nonimage'] == nonimage and
            m['reset']['reset'][key] == state['reset_sha256'] == sig(nonimage) and scene['ordinal'] == trial
            and scene['scene_seed'] == 0 and scene['instruction'].startswith('unlocked_waist:'), key, 'reset stream')
    require(scene['initial_obs'] == sig(scene['fields']) and rgb == ['|u1',[1,1,256,256,3],
            scene['frame_evidence']['latest_rgb']['sha256']], key, 'observation')
    t = dict(layout, **{k:scene[k] for k in ('scene_seed','instruction','initial_id','initial_obs')})
    pair = sig(dict(scene=fingerprint,trial={k:t[k] for k in m['proto']['pairing_fields']}))
    prior = m['byid'][key]
    require(prior['pairing_key'] == pair and prior['task'] == layout['task'] and prior['mode'] == 'tabletop',
            key, 'pair')
    group = 'Close' if cell<6 else 'Novel'
    require(group in t['task'],key,'task group')
    output = dict(id=key,cell=cell,trial_index=trial,task=t['task'],group=group,pairing_key=pair,
            scene_digest=fingerprint,scene=str(scene_file),initial_id=t['initial_id'],initial_obs=t['initial_obs'],
            reset_sha256=state['reset_sha256'],instruction=t['instruction'],frame_sha256=rgb[2],
            upright_sha256=scene['frame_evidence']['ego_upright']['sha256'])
    for label,case in CASES.items():
        entry = m['cases'][label][key]
        require(entry['trial'] == t and entry['pairing_key'] == pair and entry['scene_digest'] == fingerprint and
            entry['sig'] == m['manifests'][label] and entry['success'] is prior['success'][case] and
            entry['round'] == 'gr1_fresh' and entry['route'] == 'E-'+case and entry['render_mode'] == 'fast' and
            entry['steps'] == 720 and entry['queries'] == entry['graph_replays'] == 60 and
            entry['termination'] == 'horizon', key, case, 'episode identity')
    return output

def episode(identity):
    m = _META
    key = identity['id']
    obs = {}
    for label, case in CASES.items():
        entry = m['cases'][label][key]
        path = R/case/'rows'/(key+'.json')
        raw = path.read_bytes()
        require(str(path) == entry['file'] and sha(raw) == entry['file_sha256'], case,key,'row sha256')
        row = unseal(raw,path)
        require({k:v for k,v in row.items() if k not in ('plans','commands')} ==
            {k:v for k,v in entry.items() if k not in ('file','file_sha256')}, case,key,'episodes.jsonl')
        tracefile = R/case/'traces'/(row['sim_trace']+'.json')
        trace = signed(tracefile, row['sim_trace'])
        pose = trace['poses']['0']
        require((trace['cell'], trace['trial'], trace['steps'], trace['mode'], trace['termination']) ==
            (identity['cell'],identity['trial_index'],720,'fast','horizon') and trace['counts'] == {'real':60,'deferred':660}
            and pose['initial_id'] == identity['initial_id'] and pose['initial_id_match'] and pose['rng_match']
            and pose['scene_seed_match'] and pose['id'] == key, case,key,'trace identity')
        controls = trace['controls']
        require(len(controls) == 720 and [c['command'] for c in controls] == row['commands'] and
                not any(c['done'] for c in controls[:-1]), case,key,'control coverage')
        rewards = [float.fromhex(c['reward_hex']) for c in controls]
        positive = [step for step,v in enumerate(rewards, 1) if v > 0]
        require(all(map(math.isfinite,rewards)) and bool(positive) is row['success'] is trace['success'],
            case,key,'raw reward')
        plans = row['plans']
        require(len(plans) == len(trace['plans']) == 60 and trace['plans'][0] == identity['frame_sha256']
            and plans[0]['raw_sha256'] == identity['initial_obs'], case,key,'first frame')
        token = row['server_nonce']
        lane = m['lanes'][token]
        slot = plans[0]['lane']
        job = lane['items'][slot]
        require(job['case'] == case and job['cell'] == identity['cell'] and job['stage']=='score'
            and job['start'] <= identity['trial_index'] < job['stop'] and row['gate'] == lane['gate']
            and row['hardware'] == m['gates'][lane['uid']]['device'] and row['producer_pid'] == lane['pid'],
            case,key,'scored lane')
        for i,q in enumerate(plans):
            require(q['lane_receipt'] == token and q['lane'] == slot and q['noise'] == NOISE and
                q['executed'] == 12 and q['t5_calls'] == 1 and q['request_src'] == lane['code']['request19.py']
                and q['image']['dtype'] == 'torch.bfloat16' and q['image']['shape'] == [3,256,256]
                and q['state']['shape'] == [29] and q['chunk']['shape'] == [32,29] and
                {a:val['shape'] for a,val in q['action'].items()} == {
                    'action.'+a:[1,12,n] for a,n in [('left_arm',7),('right_arm',7),('left_hand',6),
                                                       ('right_hand',6),('waist',3)]},case,key,i,'request')
            require(('remote_text' in q) == lane['remote'] and (not lane['remote'] or
                q['remote_text']['instance'] == lane['text_instance']),case,key,i,'text')
        first = {k:plans[0][k] for k in ('image','state','noise')}
        if obs:
            require(first == obs, key,'processed input mismatch')
        obs = first
        identity[label] = dict(case=case,source='R19A/gr1_fresh',verified=True,success=int(bool(positive)),
            first_positive=positive[0] if positive else None,positive_steps=len(positive),last_positive=rewards[-1]>0,
            row=str(path),trace=str(tracefile),row_sha256=entry['file_sha256'],sim_trace=row['sim_trace'],
            plans=len(plans),steps=len(controls),lane_receipt=token,hardware=row['hardware']['uuid'])
    return dict(identity,**obs)

def run(workers=2):
    global _META
    _META = metadata()
    keys = [initial(i) for i in range(1200)]
    require(len({k['pairing_key'] for k in keys}) == 1200, 'pairing keys')
    print('R19A signatures and 1200 reset identities passed',flush=True)
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork')) as pool:
            rows = list(pool.map(episode,keys,chunksize=5))
    else:
        rows = [episode(k) for k in keys]
    counts = {c:sum(r[c]['success'] for r in rows) for c in CASES}
    cross = Counter((r['B']['success'],r['P']['success']) for r in rows)
    require(counts == dict(P=630,B=655) and cross[1,0] == 165 and cross[0,1] == 140,
            'history mismatch',counts,cross)
    out = b''.join(canonical(r)+b'\n' for r in rows)
    report = dict(status='PASS',pairs=len(rows),episodes=len(rows)*2,successes=counts,
            B_minus_P=dict(W=cross[1,0],L=cross[0,1],both=cross[1,1],neither=cross[0,0],net=cross[1,0]-cross[0,1]),
            denominator_by_group=dict(Counter(r['group'] for r in rows)),first_positive_step_base=1,
            positive_before_zero_final={c:sum(r[c]['success'] and not r[c]['last_positive'] for r in rows)
                                       for c in CASES},
            plans=sum(r[c]['plans'] for c in CASES for r in rows),
            controls=sum(r[c]['steps'] for c in CASES for r in rows),
            inputs=_META['raw'],index=str(OUT),index_sha256=sha(out),script_sha256=digest(__file__))
    return rows, out, report

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--write',action='store_true',help='Publish verified index and audit to R24 only')
    args = parser.parse_args()
    rows, archive, receipt = run(args.workers)
    if args.write:
        atomic(OUT,archive)
        atomic(SUMMARY,json.dumps(receipt,indent=2,sort_keys=True).encode()+b'\n')
    else:
        require(OUT.read_bytes() == archive and read(SUMMARY) == receipt, 'R24 history index differs')
    print(json.dumps({k:v for k,v in receipt.items() if k!='inputs'},sort_keys=True))
