"""Re-read all scored GR1 evidence on CPU after the closed-loop receipt is sealed."""
import json
import os
import subprocess
import sys
from collections import Counter
from base19 import A, PARENT, CASES, canon, check, now, read, sha, sig, signed, write
from rollup import closure_receipt

G = 'robocasa_gr1'
OUT = A/'results'/G
POSE = PARENT/'robocasa_gr1/stability/fresh_pose19.py'


def run(script, *args):
    return json.loads(subprocess.check_output([sys.executable, '-B', str(script), *args],
                                              cwd=A, text=True))


def verify():
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    receipt = OUT/'closed_loop.acceptance.json'
    check(signed(receipt) == closure_receipt(G), 'inconsistent full closure release')
    summary = read(OUT/'summary.json')
    primary = signed(A/'checks/primary_pair.json')
    check(primary['overall']['comparisons']['P42'] == summary['overall']['comparisons']['P42']
          and all(sha(OUT/c/'acceptance.json') == h for c,h in primary['receipts'].items()),
          'primary full pair result changed')
    print(now(), 'checking all four raw ledgers, traces and text transactions', file=sys.stderr, flush=True)
    audit = run(A/'src/verify19.py')
    domain = audit['domains'][G]
    check(audit['status'] == 'PASS' and domain['closed_loop'] == 'ACCEPTED'
          and domain['accepted'] == CASES and domain['new'] == 4800 and domain['reused'] == 0
          and not domain['next_missing'] and domain['committed'] == dict.fromkeys(CASES,1200)
          and domain['paired_BS2'] == dict.fromkeys(CASES[:-1],1200), 'incomplete CPU audit')
    text = audit['text_service']
    check(text['rows'] == 4800 and text['local_requests'] + text['remote_requests'] ==
          domain['fresh_t5_requests'], 'text request coverage')
    print(now(), 'checking all reset fingerprints and early poses', file=sys.stderr, flush=True)
    pose = run(POSE, '--full')
    p = pose['coverage']
    check(pose['status'] == 'COMPLETE' and p['all_four'] == p['unique_resets'] == 1200
          and p['cross_case_pairs'] == 7200 and p['by_case'] == domain['committed'], 'pose coverage')
    published = read(POSE.with_suffix('.json'))
    for key in ('coverage','observed_digest','protocol_sha256','source_sha256','pose_sha256'):
        check(pose[key] == published[key], 'pose reread mismatch '+key)
    rows = [json.loads(line) for c in CASES for line in (OUT/c/'episodes.jsonl').read_bytes().splitlines()]
    counts = Counter((r['steps'],r['queries']) for r in rows)
    calls = sum(x['queries'] for x in rows)
    check(calls == domain['fresh_t5_requests'], 'planning count')
    seconds = max(x['finished_s'] for x in rows) - signed(A/'control/RELEASE.json')['unix']
    return dict(status='PASS', scope='official E closed loop only', time=now(), verifier=sha(__file__),
                receipt=sha(receipt), pairs=sha(OUT/'paired.jsonl'), full_pose_digest=pose['observed_digest'],
                pose_coverage=p, controls=sum(x['steps'] for x in rows), plans=calls,
                lengths=[dict(steps=k[0],queries=k[1],episodes=v) for k,v in sorted(counts.items())],
                wall_s_release_to_last_commit=seconds, episodes_per_hour=len(rows)*3600/seconds, raw=audit)


if __name__ == '__main__':
    data=verify()
    if sys.argv[1:]==['--seal']:
        dest=A/'checks/closure_verification.json'
        if dest.is_file():
            prior=signed(dest)
            check(all(data[k]==prior[k] for k in ('receipt','pairs','full_pose_digest','controls','plans')),
                  'closed-loop evidence changed')
        else:
            write(dest,dict(data=data,sha256=sig(data)),seal=True)
    print(canon(data))
