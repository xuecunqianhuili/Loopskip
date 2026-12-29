"""Audit R20 GR1 parent/U trajectories. Only the two train/dev splits may produce labels.

Run after sourcing R22/env.sh. --archives independently decompresses and verifies
all mother controls, raw observations, MuJoCo backups and action components.
No simulator, GPU, formal outcome or R21 dependency.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
from collections import Counter

import numpy as np
import torch

D = Path(__file__).resolve().parents[1]
OLD = D.parent / 'R20'
SEAL = '9c3e2ff6ef3d0513964a3668afab64cf534e6db7a03f2620e2ee45485f408012'
ROUTER = '55571bc36b030386e55745cbf3ba689398249b3ac1bf208ee98ae96894817d48'
E = '1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932'
HELPERS = {
    'simcheck20': '8327451936e093a85426c28e62b0d9dfdbba9f9ba48ac3a0a02ceafc715bddd9',
    'simfinger20': 'e64ebb85e6ef8b6a8b7eda02569e54aacfc3b19d87c79e4d6e8834bd8a77ef33',
    'simroots20': '9095943d1a5b4c52bbbc19e924ddfb0411ebdea45773f304e6b594347eacf8f0',
}
RAW = 'e93769b1e0a1571798880b20e08b8b6cf9ff698bdfc1fee666844e5e464264ce'
ANCHORS = D/'collection/anchors.jsonl'
QUEUE = D/'collection/queue.jsonl'
REPORT = D/'checks/audit.json'


def check(ok, what):
    if not ok:
        raise ValueError(what)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda: f.read(2**20), b''):
            h.update(part)
    return h.hexdigest()


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sig(x):
    return sha(canon(x))


def read(p):
    return json.loads(p.read_bytes())


def atom(p, data):
    check(p.resolve().is_relative_to(D), 'output escaped R22')
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        try:
            os.link(f.name, p)
        except FileExistsError:
            check(p.read_bytes() == data, f'preserved signature conflict {p}')
        fd = os.open(p.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(f.name).unlink(missing_ok=True)


def pins():
    check(digest(OLD/'checks/seal.json') == SEAL, 'R20 seal')
    seal = read(OLD/'checks/seal.json')
    check(seal['status'] == 'PASS' and seal['weight'] == ROUTER, 'invalid R20 deployment')
    for k, p in [('weight','weights/router.pt'), ('deployment','plans/deployment.json'),
                 ('packed','checks/packed.json'), ('archives','checks/archives.json'),
                 ('protocol','plans/protocol.json')]:
        check(digest(OLD/p) == seal[k], p)
    arch = read(OLD/'checks/archives.json')
    check(arch['status']=='PASS' and arch['roots']==1536 and arch['plans']==92160, 'prior archives')
    for k, h in dict(HELPERS, **seal['sources'], simarchive20=arch['source']).items():
        check(digest(OLD/'src'/(k+'.py')) == h, 'source drift '+k)
    dep = read(OLD/'plans/deployment.json')
    protocol = read(OLD/'plans/protocol.json')
    check(protocol == dep['protocol'] and protocol['weight']['checkpoint_sha256']==E and
          dep['router_sha256']==ROUTER and dep['threshold']==0 and not dep['test'], 'deployment')
    check(digest(OLD.parent/'R13A/src/gr1_sim.py') == RAW, 'upstream control loop')
    for k,h in protocol['sources'].items():
        check(digest(k)==h, k)
    for k in ('stats','checkpoint'):
        check(digest(protocol['weight'][k]) == protocol['weight'][k+'_sha256'], k)
    packed = read(OLD/'checks/packed.json')
    check(packed['status']=='PASS' and packed['pack_sha']==digest(OLD/'checks/sim_pack.json'), 'sim_pack')
    for k in ('weights/initial.pt','labels/sim.npz','results/ridge_predictions.npz'):
        check(digest(OLD/k)==dep['files'][k], k)
    check(packed['sim_sha']==dep['files']['labels/sim.npz'], 'labels')
    return seal, dep, packed


def archives():
    import simarchive20 as a
    pack = a.read(OLD/'checks/sim_pack.json')
    proof = []
    for i,p in enumerate(sorted((a.C/'mother').glob('*.json'))):
        d = a.verify(p)
        filehash = digest(p)
        check(filehash==pack['sources'][str(p.relative_to(OLD))], 'file pin')
        proof.append((p.stem,filehash,d['archive']))
        if (i+1)%48==0:
            print(time.ctime(),i+1,sig(proof))
    check(len(proof)==1536,'archive coverage')
    print(time.ctime(),'PASS',len(proof),sig(proof))


def first_success(tr):
    rewards = [float.fromhex(c['reward_hex']) for c in tr['controls']]
    check(len(rewards)==720 and all(math.isfinite(v) for v in rewards), 'reward stream')
    return next((i for i,r in enumerate(rewards) if r>0), None)


def prior_success(first, t):
    return first is not None and first < 12*t


def stats(rows):
    def diff(a, b):
        return dict(positive=sum(x[a]>x[b] for x in rows), negative=sum(x[a]<x[b] for x in rows),
                    nonzero_roots=len({x['root'] for x in rows if x[a]!=x[b]}))
    inh = sum(r['inherited_prefix'] for r in rows)
    return dict(roots=len({x['root'] for x in rows}), anchors=len(rows),
                inherited_prefix=inh, inherited_labels=2*inh, queued=2*(len(rows)-inh),
                exact_boundary_keys=[x['key'] for x in rows if x['first_success_step']==12*x['t']],
                gate_accept=sum(x['g']>0 for x in rows),
                B_minus_A=diff('B','A'),R42_minus_A=diff('R42','A'))


def main(seal, dep, packed, source):
    import simcheck20
    import sim20 as s
    import router20 as router
    check(s.ROOT==OLD and router.ROOT==OLD and simcheck20.D==OLD,'module shadowing')
    # Fingerprints alone, including the official reset manifest, are allowed for separation.
    simcheck20.main()
    pack = s.load(OLD/'checks/sim_pack.json')
    check(pack['status']=='PASS' and pack['N']==4608 and pack['labels']==packed['sim_sha'] and
          pack['roots']==digest(s.P/'sim_roots.json') and pack['initial']==dep['files']['weights/initial.pt'],
          'R20 simulation certificate')
    with np.load(OLD/'labels/sim.npz',allow_pickle=False) as data:
        labels = {k:data[k] for k in data.files if k!='R123'}
    with np.load(OLD/'results/ridge_predictions.npz',allow_pickle=False) as data:
        win = dep['protocol']['lambda_grid'].index(dep['lambda_selected'])
        scores, decisions = data['score'][win], data['decision'][win]
    final = router.load_router(OLD/'weights/router.pt')
    start = router.load_router(OLD/'weights/initial.pt')
    for name, param in final.state_dict().items():
        if name not in ('gate.2.weight','gate.2.bias'):
            check(torch.equal(param,start.state_dict()[name]), 'selector or gate drift '+name)
    check(read(OLD/'weights/router.json')['signature']==dep['signature'],'router signature')
    noise = sha(torch.randn((1,32,29), generator=torch.Generator(device='cpu').manual_seed(42),
                            dtype=torch.float32).numpy().tobytes())
    roots = [r for r in s.load(s.P/'sim_roots.json') if r['split'] in ('train','dev')]
    check(len(roots)==len({r['root_key'] for r in roots})==1536,'root coverage')
    expect = {(z,c):n for z,n in (('train',48),('dev',16)) for c in range(24)}
    check(Counter((r['split'],r['cell']) for r in roots)==expect, 'root balance')
    rows, jobs, archive_identity = [], [], []
    simfast = dep['protocol']['sources'][str(s.FRESH/'src/simfast19.py')]

    for root in roots:
        def trial(kind, j=-1, base=None):
            location = str(s.out(root,kind,j).relative_to(OLD))
            d,tr = s.audit_trial(root,kind,j,refs,base)
            check(pack['sources'][location]==refs[location], 'source hash '+location)
            check(d['task']==root['task'] and d['id']==s.key(root) and d['trial_index']==root['index']
                  and d['ordinal']==root['ordinal'] and d['domain']=='robocasa_gr1' and d['mode']=='tabletop'
                  and d['worker']==seal['sources']['sim20'] and d['raw']==RAW and d['render']==simfast
                  and d['render_mode']=='fast' and d['plans'][0]['noise']==noise and d['queries']==d['graph_replays']
                  and d['queries']==60-(root['anchors'][j] if j>=0 else 0), 'provenance '+location)
            check(all(tr['poses']['0'][k]==root[k] for k in ('layout','movable','body','initial_id','rng_sha256'))
                  and tr['steps']==720 and tr['termination']=='horizon' and len(tr['plans'])==60, 'trace '+location)
            return d,tr
        refs = {}
        m,tr = trial('mother')
        scene = m['initial']
        check(sig(scene)==m['scene_digest'] and scene['initial_obs']==m['plans'][0]['raw_sha256']
              and scene['initial_id']==root['initial_id'] and scene['ordinal']==root['ordinal']
              and scene['rng_sha256']==root['rng_sha256'] and scene['scene_seed']==1000*root['seed'],
              'mother scene '+m['id'])
        first = first_success(tr)
        check((first is not None)==m['success'],'mother reward')
        mother_sha = refs['collection/mother/'+m['id']+'.json']
        archive_identity.append((m['id'],mother_sha,m['archive']))
        if 'null_j' in root:
            trial('null',root['null_j'],(m,tr))
        for j,t in enumerate(root['anchors']):
            k = len(rows)
            key = s.out(root,'u',j).stem
            print_key = f'{key} t={t}'
            branch,utr = trial('u',j,(m,tr))
            n = 12*t
            first_u = first_success(utr)
            A, B = int(m['success']), int(branch['success'])
            past = prior_success(first,t)
            p = branch['plans'][t]
            witness = p['witness']
            # audit_trial checks the complete replay, command by command and witness by witness.
            check(n==branch['verified_controls']==witness['clock'][0]==p['step']
                  and branch['prefix_success']==past==witness['prefix_success']
                  and all(len(witness[w])==64 for w in ('phys','controller','wrapper','rng','recent'))
                  and witness==m['plans'][t]['witness'] and branch['commands'][:n]==m['commands'][:n]
                  and tr['plans'][:t+1]==utr['plans'][:t+1] and tr['controls'][:n]==utr['controls'][:n]
                  and (first_u is not None)==bool(B), 'prefix '+print_key)
            check(not past or (A==B==1 and first_u==first), 'contradiction '+print_key)
            for name,v in dict(split=root['split'],task=root['cell'],root=root['root_key'],anchor=t,R0=A,R=B,u=p['u']).items():
                check(labels[name][k]==v, f'packed {name} '+print_key)
            for name in ('x','h','score','scores','gap','gate'):
                check(np.asarray(p[name],np.float32).tobytes()==labels[name][k].tobytes(), f'packed {name} '+print_key)
            pred = final.details(torch.from_numpy(labels['x'][k:k+1]))
            for name in ('u','score','scores','gap','h'):
                check(pred[name][0].numpy().tobytes()==labels[name][k].tobytes(), f'final {name} '+print_key)
            g = pred['gate'].item()
            u = pred['u'].item()
            check(g==scores[k] and (u if g>0 else 0)==decisions[k]==pred['route'].item(),
                  'final Gate '+print_key)
            check(1<=u<=20 and u==p['route'] and t//20==j,'raw proposal '+print_key)
            proof = dict(mother_sha256=mother_sha,u_sha256=refs['collection/u/'+key+'.json'],
                         mother_trace=m['sim_trace'],u_trace=branch['sim_trace'],archive=m['archive'],
                         scene_digest=m['scene_digest'],verified_controls=n,prefix_sha256=sig(tr['controls'][:n]),
                         reward_hex=None if first is None else tr['controls'][first]['reward_hex'],
                         first_u_success_step=first_u,raw_sha256=p['raw_sha256'],state=p['state'],image=p['image'],
                         x_sha256=sha(labels['x'][k].tobytes()),noise=noise,witness=witness)
            fields = dict(key=key,root=root['root_key'],task=root['cell'],split=root['split'],
                          ordinal=root['ordinal'],index=root['index'],t=t,j=j,u=u)
            row = dict(**fields,task_name=root['task'],seed=root['seed'],initial_id=root['initial_id'],
                       U=list(router.PATHS[u]),h=pred['h'][0].tolist(),g=g,A=A,B=B,R42=B if g>0 else A,
                       F=1 if past else None,S=1 if past else None,inherited_prefix=past,
                       first_success_step=first,proof=proof,sim_row=k)
            rows.append(row)
            if not past:
                for name,budget in (('F',39),('S',45)):
                    jobs.append(dict(**fields,branch=name,budget=budget,anchor_sha256=sig(row)))
        if len(rows)%144==0:
            print(time.ctime(), 'verified',len(rows),'queued',len(jobs),'inherited',len(rows)-len(jobs)//2)
    check(len(rows)==len({x['key'] for x in rows})==len({(x['root'],x['t']) for x in rows})==4608,'anchors')
    check(len(jobs)==len({(x['key'],x['branch']) for x in jobs}), 'job collision')
    groups = {s:stats([r for r in rows if r['split']==s]) for s in ('train','dev')}
    for split,v in groups.items():
        check(v['B_minus_A']=={k:pack[split][k] for k in v['B_minus_A']}, 'counterfactual drift')
    ab = b''.join(canon(x)+b'\n' for x in rows)
    qb = b''.join(canon(x)+b'\n' for x in jobs)
    report = dict(status='PASS',schema=1,anchors_sha256=sha(ab),queue_sha256=sha(qb),source_sha256=source,
                  roots=1536,anchors=len(rows),queued=len(jobs),inherited_prefix=sum(x['inherited_prefix'] for x in rows),
                  router=ROUTER,E=E,r20_seal=SEAL,protocol=seal['protocol'],deployment=seal['deployment'],
                  r20_roots=pack['roots'],r20_sim_pack=packed['pack_sha'],r20_labels=packed['sim_sha'],
                  noise=noise,archive_identity=sig(sorted(archive_identity)),null_replays=sum('null_j' in r for r in roots),
                  **groups)
    check(digest(__file__)==source,'audit code changed while running')
    atom(ANCHORS,ab)
    atom(QUEUE,qb)
    atom(REPORT,canon(report)+b'\n')
    print(json.dumps(report,sort_keys=True,indent=2))


def verify_index():
    report = read(REPORT)
    check(report['status']=='PASS' and report['source_sha256']==digest(__file__) and
          report['router']==ROUTER and report['E']==E and report['r20_seal']==SEAL and
          report['anchors_sha256']==digest(ANCHORS) and report['queue_sha256']==digest(QUEUE),
          'bad audit or changed code/index')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--redo', action='store_true',help='full read-only recheck of the sealed inputs')
    args=parser.parse_args()
    print(os.getpid(), time.ctime())
    torch.set_num_threads(1)
    with (D/'run/audit22.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if args.check or (REPORT.exists() and not (args.redo or args.archives)):
            print(json.dumps(verify_index(),sort_keys=True))
        else:
            source = digest(__file__)
            sealed = pins()
            if args.archives:
                archives()
            else:
                main(*sealed,source)
