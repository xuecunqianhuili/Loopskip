"""Opt-in R22 handoff. Only the signed GR1 two-group order may advance this process.

Run with CUDA_VISIBLE_DEVICES='' "$PY" -B src/after22.py --follow after sourcing env.sh.
The selftest command is pure in-memory and never opens a formal record or starts a job.
"""
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from common22 import D, birth, check, fingerprint, get, ident, lock, log, put, read, sha, sig

AUTH = 'plans/full_eval.json'
AUTH_SHA = '522d03a860b3b3cc46f129311571e8046aee42d91c4f9856fe5b5585dd918467'
GROUPS = ('Adaptive','Shuffle')
KEYS = tuple(f'{c:03d}-{j:03d}' for c in range(24) for j in range(50))
ALLOWED = frozenset(KEYS)
N = len(KEYS)
READY = 'checks/ready.json'
DEPLOY = 'plans/deployment.json'
RECEIPT = 'checks/full_eval.json'
STATE = 'state/after22.json'
LOG = 'logs/after22.jsonl'
ANALYSIS = 'src/eval22.py'
SUMMARY = 'results/formal.json'
PAIRED = 'results/formal_episodes.jsonl'
STOP = Path('state/STOP')


def authorize():
    p = D/AUTH
    check(p.is_file() and not p.is_symlink(),'missing regular approval file')
    buf = p.read_bytes()
    check(hashlib.sha256(buf).hexdigest()==AUTH_SHA,'unexpected formal authorization')
    a = json.loads(buf)
    check(a['collection']==ident() and a['domain']=='robocasa_gr1' and a['control_only'] is True and
          a['groups']==list(GROUPS) and a['tasks']==24 and a['per_task']==50 and a['each']==N
          and a['publish'] is True,'formal order mismatch')
    return dict(authorization=AUTH_SHA,collection=a['collection'])


def deploy_check():
    """Only training, calibration and engineering evidence is accessed here."""
    from release22 import verify
    from losswatch22 import objective_check
    verify(formal=True)
    audit = objective_check()
    check(audit['ready'] and audit['sealed'] and audit['reload'] and audit['checked']==4608, 'loss/reload check')
    cfg = read(DEPLOY)
    stamp = cfg.pop('signature')
    check(stamp==sig(cfg) and cfg['collection']==ident() and cfg['domain']=='robocasa_gr1'
          and cfg['params']==130 and cfg['shared_tasks']==24 and cfg['eta']==audit['eta'], 'model seal')
    rec = read(READY)
    costs = rec['calls']
    check(rec['status']=='READY_FOR_EVAL' and rec['engineering'] is True and rec['scored'] is False
          and rec['steps']==720 and rec['plans']==len(costs)==60 and rec['decision_mismatches']==0
          and set(costs)<={39,42,45} and rec['counts']==[costs.count(k) for k in (39,42,45)]
          and rec['deployment']==sha(DEPLOY),'missing engineering closure')
    return rec['deployment']


def validate_keys(keys):
    check(len(keys)==len(set(keys)) and set(keys)<=ALLOWED,'unknown, duplicate or engineering episode key')
    return len(keys)==N


def inventory(group):
    """Metadata only. The supervisor verifies records and eval22 later replays every trace."""
    check(group in GROUPS,'unexpected formal group')
    folder = D/'collection/formal'/group
    check(folder.resolve().is_relative_to(D/'collection/formal') and not folder.is_symlink(),'external output')
    stamps = {}
    for p in folder.glob('*.json'):
        check(p.is_file() and not p.is_symlink(), 'invalid episode path '+str(p))
        st = p.stat()
        stamps[p.stem] = [st.st_ino,st.st_size,st.st_mtime_ns]
    return dict(complete=validate_keys(list(stamps)),count=len(stamps),key_digest=sig(sorted(stamps)),
                inventory=sig(stamps))


def reported(s, group, collection):
    return (s.get('stage')=='formal_done' and s.get('formal')==group and s.get('collection')==collection
            and s.get('ready_for_eval') is True and s.get('formal_target')==s.get('formal_verified')==N
            and s.get('jobs')=={} and s.get('active_lanes')==0)


def guard_reason(group=None):
    """Never wait on or modify another experiment's locks.

    A same-group restart can adopt orphaned R22 children via the existing supervisor.
    Transitions to another phase always require the old workers to have exited.
    """
    if STOP.exists():
        return 'state/STOP'
    with ExitStack() as stack:
        for k in ('guardian','control'):
            if not stack.enter_context(lock(k)):
                return k+' busy'
        live = [j for j in get('state/jobs.json').values() if j.get('birth') and birth(j['pid'])==j['birth']]
        if live and (not group or not all(j.get('formal')==group and j.get('collection')==ident() for j in live)):
            return 'prior R22 jobs still active'
    return None


def primary_files():
    return [AUTH,DEPLOY,READY,ANALYSIS,PAIRED,SUMMARY]


def outputs(deployment):
    """Lightweight checks of the signed list produced by the two independent eval22 invocations."""
    summary = read(SUMMARY)
    rows = [json.loads(line) for line in Path(PAIRED).read_bytes().splitlines()]
    check(summary['source']['deployment']==deployment and summary['source']['analysis']==sha(ANALYSIS)
          and summary['ledger']==sig(rows),'mismatched analysis or paired ledger')
    check(tuple(x['id'] for x in rows)==KEYS and len({x['pairing_key'] for x in rows})==N,
          'paired episode coverage')
    check(Counter(x['cell'] for x in rows)==dict.fromkeys(range(24),50),'task count')
    for scope,n in [('All',1200),('Close',300),('Novel',900)]:
        s = summary['strata'][scope]
        for method in (*GROUPS,'R20','BS2-42'):
            m = s['methods'][method]
            check(m['n']==n and m['requests']==sum(m['counts'])==60*n,'denominator '+scope+' '+method)
        check(set(s['adaptive_vs'])=={'R20','Shuffle','BS2-42'},'comparison coverage')
    # Exceeding a budget tolerance is a measured finding, never a reason to rerun.
    return dict(files=fingerprint(primary_files()),ledger=summary['ledger'],
                formal_hashes={g:sig([x['hashes'][g] for x in rows]) for g in GROUPS})


class After:
    def __init__(self,binding):
        self.binding = binding
        self.script = sha(__file__)
        old = get(STATE)
        if Path(STATE).exists():
            check(all(old.get(k)==v for k,v in binding.items()),'existing handoff belongs to another order')
        self.done = old.get('groups',{})
        self.deployment = old.get('deployment')
        self.attempt = old.get('attempt',0)
        self.previous = old if old.get('child_birth') else None
        self.last = None
        self.last_logged = 0.

    def update(self,stage,**detail):
        now = time.time()
        row = dict(**self.binding,script=self.script,stage=stage,pid=os.getpid(),birth=birth(os.getpid()),
                   updated=now,attempt=self.attempt,groups=self.done,deployment=self.deployment,**detail)
        put(STATE,row)
        event = (stage,detail.get('group'),detail.get('reason'),detail.get('error'))
        if event!=self.last or now-self.last_logged>=1200:
            log(LOG,handoff=row)
            self.last,self.last_logged = event,now
            print(time.strftime('%F %T',time.gmtime(now)),stage,detail,flush=True)

    def validate(self):
        check(authorize()==self.binding and sha(__file__)==self.script,'authorization or monitor changed')

    def wait_idle(self,group=None):
        while True:
            self.validate()
            old = self.previous
            if old and birth(old['child'])==old['child_birth']:
                self.update('waiting_for_idle',group=group,reason='previous subprocess',child=old['child'],
                            child_birth=old['child_birth'])
                time.sleep(20)
                continue
            self.previous = None
            why = guard_reason(group)
            if not why:
                return
            self.update('waiting_for_idle',group=group,reason=why)
            time.sleep(20)

    def wait_ready(self):
        while not Path(READY).is_file() or STOP.exists():
            self.validate()
            state = get('STATUS.json')
            self.update('waiting_for_ready',reason='state/STOP' if STOP.exists() else state.get('stage'),
                        verified_branches=state.get('real_done'),target_branches=state.get('real_target'))
            time.sleep(30)
        self.validate()
        deployment = deploy_check()
        check(self.deployment in (None,deployment),'refusing a different deployment')
        self.deployment = deployment

    def run(self,stage,argv,group=None):
        self.wait_idle(group)
        self.validate()
        check(sha(DEPLOY)==self.deployment and not STOP.exists(),'changed deployment or paused')
        if group:
            check(deploy_check()==self.deployment,'release changed before '+group)
        logfile = 'logs/after22-'+(group or stage)+'.log'
        self.update('starting_'+stage,group=group,log=logfile)
        with open(logfile,'a') as out:
            print(time.strftime('%F %T',time.gmtime()),'command',argv,flush=True,file=out)
            with subprocess.Popen(argv,cwd=D,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),
                                  stdout=out,stderr=subprocess.STDOUT) as p:
                started = birth(p.pid)
                while True:
                    info = {}
                    if group:
                        status = get('STATUS.json')
                        if status.get('formal')==group and status.get('collection')==self.binding['collection']:
                            info = dict(verified=status.get('formal_verified'),total=N,
                                        supervisor=status.get('control'),control_stage=status.get('stage'),
                                        last_issue=status.get('last_issue'),eta=status.get('eta'))
                    self.update(stage,group=group,log=logfile,child=p.pid,child_birth=started,**info)
                    try:
                        rc = p.wait(timeout=45)
                        break
                    except subprocess.TimeoutExpired:
                        pass
        check(rc==0,f'{stage} exited {rc}, see {logfile}')
        self.validate()
        self.wait_idle()

    def group(self,g):
        # Verify exact official names, independent of the engineering Adaptive receipt.
        # Recheck closure after a previous supervisor has finished while we were offline.
        if g not in self.done:
            self.wait_idle(g)
        before = inventory(g)
        old = self.done.get(g)
        if old==before and before['complete']:
            return
        if before['complete'] and reported(get('STATUS.json'),g,self.binding['collection']):
            self.wait_idle()
        else:
            self.run('formal',['bash','run/supervise.sh','--formal',g],group=g)
        new = inventory(g)
        check(new['complete'] and reported(read('STATUS.json'),g,self.binding['collection']),
              'incomplete or unverified '+g+' closure')
        self.done[g] = new
        self.attempt = 0
        self.update('group_verified',group=g,verified=N,total=N)

    def both(self):
        for g in GROUPS:
            check(self.done[g]['complete'] and inventory(g)==self.done[g], 'formal inventory changed '+g)

    def accepted(self):
        v = read(RECEIPT)
        stamp = v.pop('signature')
        check(stamp==sig(v) and v['status']=='PASS' and v['deployment']==self.deployment and
              all(v.get(k)==x for k,x in self.binding.items()) and v['groups']==list(GROUPS)
              and v['each']==N and v['paired']==N,'conflicting formal receipt')
        check(v['files']==fingerprint(primary_files()),'sealed formal evidence changed')
        self.done = v['inventory']
        self.both()
        self.update('complete',receipt=RECEIPT,signature=stamp)

    def process(self):
        self.wait_ready()
        if Path(RECEIPT).exists():
            self.wait_idle()
            self.accepted()
            return
        for group in GROUPS:
            self.group(group)
        self.both()
        check(deploy_check()==self.deployment,'release changed before evaluation')
        self.run('publish',[sys.executable,'-B',ANALYSIS,'publish'])
        self.both()
        self.run('verify',[sys.executable,'-B',ANALYSIS,'verify'])
        self.both()
        self.validate()
        check(deploy_check()==self.deployment,'release changed at verification')
        evidence = outputs(self.deployment)
        result = dict(**self.binding,status='PASS',domain='robocasa_gr1',groups=list(GROUPS),
                      each=N,paired=N,episodes=2*N,requests=120*N,steps=1440*N,
                      deployment=self.deployment,inventory=self.done,monitor=self.script,
                      publish='PASS',verify='PASS',**evidence)
        result['signature'] = sig(result)
        put(RECEIPT,result,True)
        self.accepted()

    def follow(self):
        while True:
            try:
                self.process()
                return
            except Exception as exc:
                self.attempt += 1
                detail = traceback.format_exc()
                delay = min(600,30*2**min(self.attempt-1,5))
                log(LOG,error=detail,retry_s=delay,attempt=self.attempt)
                self.update('retry',error=str(exc),retry_s=delay)
                print(detail,flush=True)
                time.sleep(delay)


def selftest():
    from unittest.mock import patch
    from copy import deepcopy
    mod = sys.modules[__name__]
    binding = authorize()
    def rejects(op):
        try:
            op()
        except ValueError:
            return
        raise AssertionError('expected rejection')
    with patch.object(mod,'AUTH_SHA','0'*64):
        rejects(authorize)
    check(validate_keys(KEYS) and not validate_keys(KEYS[:-1]),'coverage')
    for k in (KEYS[0],'000-engineering-000','024-000','000-050'):
        rejects(lambda:validate_keys((*KEYS[:-1],k)))
    ok = dict(stage='formal_done',ready_for_eval=True,collection=binding['collection'],
              formal='Adaptive',formal_target=N,formal_verified=N,jobs={},active_lanes=0)
    def verified(s):
        return reported(s,'Adaptive',binding['collection'])
    check(verified(ok),'complete group')
    for k,v in [('stage','formal'),('formal_verified',N-1),('formal_verified',N+1),('active_lanes',1),
                ('formal','Shuffle'),('collection','other'),('ready_for_eval',False),('jobs',{'live':1})]:
        check(not verified(dict(ok,**{k:v})),'reject '+k)
    status,done,ran,receipts = {},dict.fromkeys(GROUPS,0),[],{}
    def mock_inventory(g):
        return dict(complete=done[g]==N,count=done[g],inventory=sig([g,done[g]]))
    def mock_run(stage,argv,group=None):
        ran.append(group or stage)
        if group:
            check(argv==['bash','run/supervise.sh','--formal',group],'group CLI')
            done[group]=N-int(group=='Shuffle' and ran.count(group)==1)
            status.update(ok,formal=group,formal_verified=done[group])
        else:
            check(argv==[sys.executable,'-B',ANALYSIS,stage] and set(done.values())=={N},'early publication')
    def mock_put(k,obj,seal=False):
        check(k==RECEIPT and k not in receipts and seal,'immutable receipt')
        receipts[k]=deepcopy(obj)
    fake = object.__new__(After)
    fake.binding,fake.deployment,fake.script,fake.done,fake.attempt = binding,'release',sha(__file__),{},0
    fake.wait_idle = fake.wait_ready = fake.update = lambda *a,**kw:None
    fake.run = mock_run
    def mock_read(k):
        return deepcopy(status if k=='STATUS.json' else receipts[k])
    with patch.object(Path,'exists',lambda p:str(p) in receipts), \
         patch.object(subprocess,'Popen',side_effect=AssertionError('real job')), \
         patch.multiple(mod,inventory=mock_inventory,read=mock_read,get=mock_read,put=mock_put,
                        outputs=lambda x:dict(files={}),fingerprint=lambda x:{},deploy_check=lambda:'release'):
        rejects(fake.process)
        check(ran==list(GROUPS) and set(fake.done)=={'Adaptive'} and not receipts,'partial group')
        fake.process()
        fake.process()
        check(ran==['Adaptive','Shuffle','Shuffle','publish','verify'],'resume order')
        check(receipts[RECEIPT]['paired']==N and receipts[RECEIPT]['requests']==N*120,'pairing count')
        done['Adaptive']-=1
        rejects(fake.process)
    print('PASS authorization, 24x50 keys, drain checks, partial group recovery, publish, verify, immutable receipt (mock only)')


def main():
    check(__debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU handoff only')
    binding = authorize()
    with lock('after22') as acquired:
        if not acquired:
            print('R22 handoff already running')
            return
        After(binding).follow()


if __name__=='__main__':
    if sys.argv[1:]==['--follow']:
        main()
    elif sys.argv[1:]==['selftest']:
        selftest()
    else:
        raise SystemExit('usage: after22.py --follow | selftest')
