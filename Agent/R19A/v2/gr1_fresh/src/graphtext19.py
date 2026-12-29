"""Optional GR1 B1 T5 CUDA graph. Only the native WanTextEncoder forward is captured."""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import secrets
import socket
import stat
import statistics
import sys
import time

from base19 import A, CASES, ROOT, check, model, now, read, sha, sig, signed, write
import textserver19 as server

DOMAIN = server.DOMAIN
CHECKS = A/'checks'/DOMAIN
ENTRY = sha(Path(__file__))
STATIC = 'be83822ad9ae7abc0d5e15a8ef62bd4cac0a2bda7f4acec8e76ca3c2b35a0cf7'
TEMPLATE = "A video recorded from a robot's point of view executing the following instruction: {task}"
WARMUP = 2


def _folder(uid):
    check(re.fullmatch(r'GPU-[0-9a-f-]{36}',uid), 'bad T5 UUID')
    return CHECKS/'graphtext'/uid


def _inputs(uid):
    """Read signed reference digests and real instructions. No policy row is loaded."""
    _folder(uid)
    gate = read(CHECKS/'gates'/(uid+'.json'))
    proof = signed(CHECKS/'request_gates'/(uid+'.json'))
    ref = signed(CHECKS/'static_instruction_equivalence.json')
    check(sig(ref)==STATIC and proof['actual']==sig(gate) and proof['tests']==sig(gate['tests'])
          and gate['status']==proof['status']=='PASS' and gate['domain']==proof['domain']==DOMAIN
          and gate['device']['uuid']==proof['uuid']==uid and gate['weight']==ref['weight']==model(DOMAIN)
          and proof['entry']==ref['entry']==sha(A/'src/request19.py')
          and sha(ROOT/'third_git/LoopedWAM/src/loopedwam/data/text.py')==ref['original_prompt_encoder']
          and server.SOURCE==sha(A/'src/textserver19.py') and ENTRY==sha(Path(__file__)),
          'T5 reference or source mismatch')
    refs = {}
    for task,item in zip(ref['texts'],ref['proof'],strict=True):
        prompt = TEMPLATE.format(task=task)
        check(sig(prompt)==item['prompt'] and item['independent']==item['repeat'], 'invalid static T5 proof')
        refs[prompt] = item['independent']
    check(len(refs)==len(ref['proof'])==40 and ref['direct_encodes']==80,'incomplete prompt set')
    real = []
    for row in gate['tests']:
        key,test = row['id'],row['test']
        check(re.fullmatch('[0-9]{3}-[0-9]{3}',key),'bad GR1 gate key')
        scene_path = A/'results'/DOMAIN/'scenes'/(key+'.json')
        scene = signed(scene_path)
        path = A/'latency'/DOMAIN/'inputs'/(key+'.npz')
        archive = read(path.with_suffix('.json'))
        prompt = TEMPLATE.format(task=scene['instruction'])
        check(sig(scene)==row['scene'] and scene['instruction']==test['instruction']
              and archive['scene']==sha(scene_path) and archive['sha256']==sha(path)
              and set(test['paths'])==set(CASES)
              and all(t['byte_equal'] and t['graph_replays']==1 for t in test['paths'].values())
              and prompt in refs, 'unverified GR1 gate prompt')
        real.append(prompt)
    check(len(real)==len(set(real))==2, 'two distinct gate prompts required')
    binding = dict(uuid=uid,gate=sig(gate),request_gate=sig(proof),static=STATIC,
                   entry=server.SOURCE,graphtext19=ENTRY,official=ref['original_prompt_encoder'],
                   gate_inputs=[dict(id=x['id'],scene=x['scene'],prompt=sig(p),paths=sig(x['test']['paths']))
                                for x,p in zip(gate['tests'],real)])
    return binding, refs, real


class Forward:
    """A caller supplies both fresh native token tensors for each complete forward."""
    def __init__(self, native, prompt):
        import torch
        check(not native.encoder.training and not native.memo and native.cache_dir is None,
              'dirty encoder at capture')
        ids,mask = native.tokenizer([prompt],return_mask=True,add_special_tokens=True)
        self.ids = ids.to(native.device)
        self.mask = mask.to(device=native.device,dtype=torch.bool)
        check(self.ids.shape==self.mask.shape==(1,128) and self.ids.dtype==torch.long,
              'unexpected native token shape')
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                native.encoder(self.ids,self.mask)
            with torch.cuda.graph(self.graph,stream=stream):
                self.scratch = native.encoder(self.ids,self.mask)
            check(self.scratch.dtype==torch.bfloat16 and self.scratch.shape==(1,128,4096)
                  and self.scratch.device==native.device, 'invalid captured output')
        torch.cuda.current_stream().wait_stream(stream)
        self.calls = 0

    def __call__(self, ids, mask):
        for dst,src in ((self.ids,ids),(self.mask,mask)):
            check(dst.shape==src.shape and dst.dtype==src.dtype and dst.device==src.device,
                  'B1 graph input mismatch')
            dst.copy_(src)
        self.graph.replay()
        self.calls += 1
        return self.scratch


class GraphPrompt:
    """Keep native tokenization, single-prompt packaging, CPU masking and one-call memo."""
    cache_dir = None

    def __init__(self, native, prompt):
        self.native = copy.copy(native)
        self.native.memo = self.memo = {}
        self.native.encoder = self.forward = Forward(native,prompt)
        self.weights = native.encoder  # keep the actual captured parameter addresses alive

    def __call__(self, prompt):
        check(not self.memo and self.native.cache_dir is None, 'unexpected text reuse')
        before = self.forward.calls
        try:
            pair = self.native(prompt)
            check(self.forward.calls==before+1 and self.memo[prompt] is pair,'missing B1 graph replay')
            return pair
        finally:
            # The official CPU copy and padding operation finish before this storage is cleared.
            self.forward.scratch.zero_()


def _parts(payload):
    check(len(payload)==server.PAYLOAD, 'short graph T5 payload')
    view = memoryview(payload)
    return [dict(shape=[128,4096],dtype='torch.bfloat16',sha256=sha256(view[:server.CONTEXT_BYTES]).hexdigest()),
            dict(shape=[128],dtype='torch.bool',sha256=sha256(view[server.CONTEXT_BYTES:]).hexdigest())]


class Loopback:
    """Exercise the actual byte protocol in private. No service marker or scoring log entries."""
    def __init__(self, listener, pool, meta):
        listener.bind(b'\0r19a-bench-'+secrets.token_hex(24).encode())
        listener.listen(1)
        listener.settimeout(server.TIMEOUT)
        self.listener,self.pool = listener,pool
        self.peer = dict(meta,pid=os.getpid(),birth=server._birth(os.getpid()),instance=secrets.token_hex(16),
                         entry=server.SOURCE,socket=listener.getsockname())
        self.index = 0

    def client(self, data):
        start = time.monotonic_ns()
        payload,proof = server._transfer(self.peer,data,server.TIMEOUT)
        return payload,proof,time.monotonic_ns()-start

    def measure(self, encoder, prompt):
        self.index += 1
        pending = self.pool.submit(self.client,prompt.encode('utf-8'))
        conn,_ = self.listener.accept()
        log = io.StringIO()
        with conn:
            req = server._accept(conn,self.peer['instance'])
            check(req[0]==os.getpid() and req[2]==prompt, 'foreign benchmark request')
            with contextlib.redirect_stdout(log):
                server._respond(conn,encoder,req,self.index)
        payload,proof,rtt = pending.result(timeout=server.TIMEOUT)
        ns = round(proof['encode_s']*1e9)
        nonce = proof['nonce']
        expected = f"T5 {self.index} {os.getpid()} {nonce} {ns} {proof['prompt_sha256']} {proof['output_sha256']}"
        check(log.getvalue().strip()==expected and proof['request_id']==self.index and not encoder.memo,
              'loopback T5 transaction mismatch')
        return payload,dict(id=self.index,nonce=nonce,encode_ns=ns,round_trip_ns=rtt,
                            output_sha256=proof['output_sha256'],prompt_sha256=proof['prompt_sha256'])


def _sequence(refs,real):
    # The first four pairs explicitly test A/B/A/B. The other 40 cover every signed instruction.
    return [*real,*real,*refs]


def _pairs(eager, graph, meta, refs, real, rows):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as listener, ThreadPoolExecutor(1) as pool:
        bench = Loopback(listener,pool,meta)
        for i,prompt in enumerate(_sequence(refs,real)):
            order = ['graph','eager'] if i%2 else ['eager','graph']
            row = dict(prompt=sig(prompt),order=order)
            payload = {}
            for kind in order:
                payload[kind],row[kind] = bench.measure(graph if kind=='graph' else eager,prompt)
            row['byte_equal'] = payload['eager']==payload['graph']
            row['parts'] = _parts(payload['graph'])
            rows.append(row)
            del payload
            check(row['byte_equal'] and row['parts']==refs[prompt],'T5 output or static reference mismatch')


def _summary(rows, refs, real):
    nonces,outputs = set(),{}
    for i,(row,prompt) in enumerate(zip(rows,_sequence(refs,real),strict=True)):
        order = ['graph','eager'] if i%2 else ['eager','graph']
        check(row['order']==order and row['byte_equal'] is True and row['prompt']==sig(prompt)
              and row['parts']==refs[prompt], 'invalid graph comparison')
        for j,kind in enumerate(order):
            t = row[kind]
            nonce,digest = t['nonce'],t['output_sha256']
            check(t['id']==2*i+j+1 and re.fullmatch('[0-9a-f]{32}',nonce) and nonce not in nonces
                  and t['prompt_sha256']==sha256(prompt.encode('utf-8')).hexdigest()
                  and re.fullmatch('[0-9a-f]{64}',digest) and outputs.setdefault(prompt,digest)==digest
                  and type(t['encode_ns']) is type(t['round_trip_ns']) is int
                  and 0<t['encode_ns']<=t['round_trip_ns'], 'invalid T5 graph timing proof')
            nonces.add(nonce)
    check(len({outputs[p] for p in real})==2,'gate prompt collapse')
    summary = {}
    for key in ('encode_ns','round_trip_ns'):
        times = {}
        for kind in ('eager','graph'):
            values = sorted(r[kind][key]/1e6 for r in rows)
            times[kind] = dict(mean=statistics.fmean(values),p50=statistics.median(values),
                               p95=values[(95*len(values)-1)//100])
        times['speedup'] = times['eager']['mean']/times['graph']['mean']
        summary[key[:-2]+'ms'] = times
    return summary


def _benefit(summary):
    return all(m['graph'][k]<m['eager'][k] for m in summary.values() for k in ('mean','p50'))


def _memory(torch):
    dev = torch.cuda
    dev.synchronize()
    free,total = dev.mem_get_info()
    return dict(allocated=dev.memory_allocated(),reserved=dev.memory_reserved(),
                peak_allocated=dev.max_memory_allocated(),peak_reserved=dev.max_memory_reserved(),
                device_free=free,device_total=total)


def _receipt(path, doc):
    return dict(path=str(path),sha256=sha(path),sig=sig(doc),stage=doc['stage'],status=doc['status'],
                graphtext19=doc['binding']['graphtext19'],uuid=doc['binding']['uuid'],
                timing_ms=doc.get('timing_ms'),peak_reserved=doc.get('memory',{}).get('end',{}).get('peak_reserved'))


def verify(path,uid,stage='textbench'):
    """Supervisor-safe verification of a sealed, unscored gate. No GPU libraries required."""
    path = Path(path)
    check(path.parent==_folder(uid) and path.name.startswith(stage+'-') and not path.is_symlink(),
          'foreign graph gate')
    doc = signed(path)
    binding,refs,real = _inputs(uid)
    check(doc['status']=='PASS' and doc['scored'] is False and doc['stage']==stage and doc['binding']==binding
          and doc['B']==1 and doc['dtype']=='torch.bfloat16' and doc['native']['memo'] is False
          and doc['native']['gate']==binding['gate'] and doc['native']['uuid']==uid
          and doc['replays']==WARMUP+len(_sequence(refs,real)), 'incomplete graph gate')
    summary = _summary(doc['pairs'],refs,real)
    check(summary==doc['timing_ms'] and _benefit(summary),'graph gate has no measured gain')
    end = doc['memory']['end']
    check(end['peak_reserved']>=end['peak_allocated']>=end['allocated']>=doc['native']['t5_bytes']>10*1024**3,
          'invalid T5 peak evidence')
    return _receipt(path,doc)


def approved(uid):
    """Use the latest attempt on this UUID only. A failed attempt supersedes earlier gates."""
    path = max(_folder(uid).glob('textbench-*.json'),default=None)
    if path is None:
        return None
    try:
        return verify(path,uid)
    except (ValueError,OSError,KeyError,TypeError):
        return None


def _run(uid,stage):
    binding,refs,real = _inputs(uid)
    stamp = time.time_ns()
    path = _folder(uid)/f'{stage}-{stamp}-{os.getpid()}.json'
    doc = dict(stage=stage,domain=DOMAIN,status='FAIL',scored=False,started=now(),pid=os.getpid(),
               birth=server._birth(os.getpid()),binding=binding,B=1,dtype='torch.bfloat16',pairs=[],memory={})
    start = time.monotonic()
    try:
        import torch
        check(torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==uid,
              'incorrect graph T5 device')
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
        memory = doc['memory']
        memory['initial'] = _memory(torch)
        doc.update(torch=str(torch.__version__),cuda=torch.version.cuda)
        eager,meta = server._native(uid)
        doc['native'] = dict(meta)
        memory['resident'] = _memory(torch)
        graph = GraphPrompt(eager,real[0])
        for prompt in real[:WARMUP]:
            check(server._encode(eager,prompt)[0]==server._encode(graph,prompt)[0],'T5 warmup mismatch')
        memory['warmed'] = _memory(torch)
        _pairs(eager,graph,meta,refs,real,doc['pairs'])
        doc['replays'] = graph.forward.calls
        doc['timing_ms'] = _summary(doc['pairs'],refs,real)
        memory['end'] = _memory(torch)
        check(doc['replays']==WARMUP+len(doc['pairs']) and not graph.memo and not eager.memo,
              'T5 graph replay coverage')
        check(_benefit(doc['timing_ms']), 'graph has no measured T5 gain')
        doc['status'] = 'PASS'
    except Exception as error:
        doc['error'] = f'{type(error).__name__}: {error}'
        if doc['memory'] and 'end' not in doc['memory']:
            with contextlib.suppress(Exception):
                doc['memory']['end'] = _memory(torch)
        raise
    finally:
        doc.update(finished=now(),elapsed_s=time.monotonic()-start)
        write(path,dict(data=doc,sha256=sig(doc)),seal=True)
        print('GRAPH_T5_GATE',json.dumps(_receipt(path,doc),sort_keys=True),flush=True)
    receipt = verify(path,uid,stage)
    return graph,dict(meta,graphtext19=ENTRY,graph_gate=receipt)


def main(job):
    os.umask(0o077)
    stage = job['stage']
    check(job['domain']==DOMAIN and stage in ('textbench','text') and os.environ.get('R19A_LEASE'),
          'graph T5 job scope')
    uid = os.environ['CUDA_VISIBLE_DEVICES']
    _folder(uid)
    if stage=='textbench':
        _run(uid,stage)
        return
    server._private(server.CONTROL,stat.S_ISDIR)
    instance = secrets.token_hex(16)
    name = sha256(os.fsencode(server.CONTROL.resolve())).hexdigest()
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as unique:
        unique.bind(b'\0r19a-t5-'+name.encode())
        if not server._stopped(instance):
            graph,meta = _run(uid,stage)
            if not server._stopped(instance):
                server._serve(graph,meta,instance)


if __name__=='__main__':
    main(json.loads(sys.argv[1]))
