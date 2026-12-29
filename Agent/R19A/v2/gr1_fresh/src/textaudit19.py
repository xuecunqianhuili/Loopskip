"""Read-only CPU reconciliation of fresh GR1 score rows with resident T5 server logs."""
from array import array
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time

from base19 import check, read, sha, sig, signed

A = Path(__file__).resolve().parents[1]
DOMAIN = 'robocasa_gr1'
DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
CASES = ('P42','BS2-42','F60','U36')
OUTPUT = (([128,4096],'torch.bfloat16'),([128],'torch.bool'))
LOG_LINE = re.compile(rb'T5 ([1-9][0-9]*) ([1-9][0-9]*) ([0-9a-f]{32}) ([1-9][0-9]*) ([0-9a-f]{64}) ([0-9a-f]{64})')


def _hex(value, length=64):
    check(isinstance(value,str) and len(value)==length and re.fullmatch('[0-9a-f]+',value),
          'invalid T5 digest or nonce')
    return value


def _stats(series):
    if not series:
        return dict(n=0,mean=None,p50=None,p95=None,p99=None,max=None)
    values = sorted(series)
    def q(p):
        x = (len(values)-1)*p
        lo = int(x)
        return values[lo] + (x-lo)*(values[math.ceil(x)]-values[lo])
    return dict(n=len(values),mean=math.fsum(values)/len(values),p50=q(.5),p95=q(.95),
                p99=q(.99),max=values[-1])


def _reference():
    # Only the independent encoder hashes are used. No archived episode enters this audit.
    path = A/'checks'/DOMAIN/'static_instruction_equivalence.json'
    if not path.exists():
        return {}
    ref = signed(path)
    out = {}
    for item in ref['proof']:
        check(item['independent']==item['repeat'], 'independent T5 reference mismatch')
        out[item['prompt']] = item['independent']
    return out


def _lane(row, case, release, cache):
    key = _hex(row['server_nonce'])
    if key not in cache:
        path = A/'checks'/DOMAIN/'lanes'/(key+'.json')
        lane = signed(path)
        check(sig(lane)==key and lane['B']==1 and lane['code']==release['code']
              and lane['release']==sig(release) and lane['mode']==release['mode'],
              'GR1 lane or release mismatch')
        check(type(lane['remote']) is bool and lane['resident'] is (not lane['remote']),
              'ambiguous T5 placement')
        if lane['remote']:
            server = lane['text_server']
            check(server['instance']==lane['text_instance'] and
                  datetime.fromisoformat(server['started'])<=datetime.fromisoformat(lane['time']),
                  'lane T5 instance mismatch')
        else:
            check(lane['text_server'] is None, 'unexpected remote endpoint')
        cache[key] = lane
    lane = cache[key]
    index = row['plans'][0]['lane']
    check(type(index) is int and 0<=index<len(lane['items']), 'bad lane index')
    job = lane['items'][index]
    check(job['stage']=='score' and job['domain']==DOMAIN and job['case']==case and
          job['cell']==row['cell'] and job['start']<=row['trial_index']<job['stop'] and
          row['producer_pid']==lane['pid'] and row['hardware']['uuid']==lane['uid'] and
          row['gate']==lane['gate'] and row['render_mode']==lane['mode'] and
          row['finished_s']>=datetime.fromisoformat(lane['time']).timestamp(), 'wrong formal lane')
    return lane, index


def _claim(row, plan, server, prompt, prompt_digest, refs, outputs, metrics):
    text = plan['remote_text']
    check(all(text[k]==server[k] for k in ('instance','uuid','pid','birth','entry')),
          'wrong T5 server identity')
    check(text['prompt_sha256']==prompt_digest,'official GR1 prompt mismatch')
    digest = _hex(text['output_sha256'])
    check(len(text['output'])==2, 'missing T5 output')
    components = []
    for item,(shape,dtype) in zip(text['output'],OUTPUT):
        check(item['dtype']==dtype and item['shape']==shape and
              all(type(d) is int for d in item['shape']), 'T5 output layout mismatch')
        components.append(_hex(item['sha256']))
    output = (digest,*components)
    check(outputs.setdefault(prompt_digest,output)==output, 'T5 output changed for same prompt')
    if prompt in refs:
        check(text['output']==refs[prompt], 'independent T5 output mismatch')
    index, nonce = text['request_id'], _hex(text['nonce'],32)
    check(type(index) is int and index>0, 'invalid T5 request id')
    encode, trip = text['encode_s'], text['round_trip_s']
    queue, prep, total = plan['queue_s'],plan['prepare_text_s'],plan['seconds']
    service = plan['service_s']
    check(all(type(x) in (int,float) and math.isfinite(x) for x in (encode,trip,queue,prep,total,service))
          and 0<encode<=trip<=prep<=total and 0<=queue and service>0
          and prep+queue+service<=total+1e-8, 'invalid remote request timing')
    ns = round(encode*1e9)
    check(ns>0 and ns/1e9==encode,'T5 encoding time precision mismatch')
    metrics['encode_s'].append(encode)
    metrics['round_trip_s'].append(trip)
    metrics['round_trip_minus_encode_s'].append(trip-encode)
    metrics['policy_queue_s'].append(queue)
    metrics['prepare_text_s'].append(prep)
    line = f"T5 {index} {row['producer_pid']} {nonce} {ns} {prompt_digest} {digest}"
    return index, bytes.fromhex(nonce), sha256(line.encode('ascii')).digest()


def _rows(files, code):
    counts = Counter()
    claims, servers, lanes, outputs = defaultdict(dict), {}, {}, {}
    metrics = {k:array('d') for k in ('encode_s','round_trip_s','round_trip_minus_encode_s',
                                      'policy_queue_s','prepare_text_s')}
    nonces = set()
    if files:
        release = signed(A/'control/RELEASE.json')
        check(release['status']=='READY' and release['mode'] in ('fast','native')
              and all(release['code'][k]==v for k,v in code.items()),
              'unreleased text source')
        refs = _reference()
    for path in files:
        case = path.parent.parent.name
        row = signed(path)
        check(case in CASES and path.resolve()==path and row.get('round')=='gr1_fresh'
              and row['domain']==DOMAIN and row['route']=='E-'+case
              and 0<=row['cell']<24 and 0<=row['trial_index']<50
              and path.stem==row['id']==f"{row['cell']:03d}-{row['trial_index']:03d}"
              and 0<len(row['plans'])==row['queries']==row['graph_replays'], 'foreign GR1 score row')
        lane,index = _lane(row,case,release,lanes)
        instruction = row['trial']['instruction']
        scene = signed(A/'results'/DOMAIN/'scenes'/path.name)
        check(isinstance(instruction,str) and instruction.strip() and instruction==scene['instruction']
              and sig(scene)==row['scene_digest'], 'unbound formal instruction')
        prompt = DEFAULT_PROMPT.format(task=instruction)
        digest = sha256(prompt.encode('utf-8')).hexdigest()
        reference = sig(prompt)
        remote = lane['remote']
        kind = 'remote' if remote else 'local'
        counts[kind+'_rows'] += 1
        previous = 0
        for plan in row['plans']:
            check(plan['lane']==index and plan['lane_receipt']==row['server_nonce'] and
                  plan['t5_calls']==1 and plan['request_src']==code['request19.py'] and
                  ('remote_text' in plan)==remote and ('placement' in plan)==lane['resident'],
                  'invalid request provenance')
            counts[kind+'_requests'] += 1
            if not remote:
                continue
            server = lane['text_server']
            instance = _hex(server['instance'],32)
            check(servers.setdefault(instance,server)==server,'conflicting T5 service metadata')
            rid,nonce,line = _claim(row,plan,server,reference,digest,refs,outputs,metrics)
            check(rid>previous and rid not in claims[instance], 'duplicate or reordered T5 request')
            check(nonce not in nonces, 'duplicate T5 nonce')
            previous = rid
            nonces.add(nonce)
            claims[instance][rid] = line
            counts['independent_hash_matches'] += int(reference in refs)
    return counts,claims,servers,metrics


def _logs(claims, servers, entry, now):
    summaries, seen = {}, set()
    gates = {}
    history = {r['log']:r for r in (read(f) for f in
               (A/'control/history').glob(DOMAIN+'-text-*.json'))}
    skipped = 0
    for path in sorted((A/'logs').glob(DOMAIN+'-text-*.log')):
        check(not path.is_symlink(), 'unexpected text log link')
        ready, requested = None, 0
        n = total_ns = formal_ns = 0
        with path.open('rb') as f:
            for raw in f:
                if not raw.endswith(b'\n'):
                    continue  # In-flight print. Referenced requests must always be complete.
                line = raw[:-1]
                if line.startswith(b'T5_READY '):
                    check(ready is None,'multiple ready records in T5 log')
                    ready = json.loads(line[9:])
                    inst = _hex(ready['instance'],32)
                    check(inst not in summaries and ready['domain']==DOMAIN and ready['protocol']=='R19AT5v1'
                          and ready['memo'] is False and ready['B']==1 and ready['entry']==entry
                          and ready['pid']>1 and str(ready['birth']).isdigit(), 'invalid T5 ready record')
                    check(inst not in servers or ready==servers[inst], 'T5 lane and log mismatch')
                    uid = ready['uuid']
                    check(re.fullmatch(r'GPU-[a-zA-Z0-9-]+',uid), 'invalid T5 UUID')
                    if uid not in gates:
                        gate = read(A/'checks'/DOMAIN/'gates'/(uid+'.json'))
                        check(gate['status']=='PASS' and gate['domain']==DOMAIN and
                              gate['device']['uuid']==uid, 'unapproved T5 device')
                        gates[uid] = sig(gate)
                    check(ready['gate']==gates[uid], 'T5 gate mismatch')
                    pending = claims.get(inst,{})
                    requested = len(pending)
                elif line.startswith(b'T5 '):
                    m = LOG_LINE.fullmatch(line)
                    check(ready is not None and m and int(m[1])==n+1, 'T5 log sequence mismatch')
                    n += 1
                    nonce = bytes.fromhex(m[3].decode())
                    check(nonce not in seen, 'duplicate nonce in T5 logs')
                    seen.add(nonce)
                    total_ns += int(m[4])
                    if n in pending:
                        check(sha256(line).digest()==pending.pop(n), 'request and T5 log mismatch')
                        formal_ns += int(m[4])
        if ready is None:
            skipped += 1
            continue
        check(not pending, 'missing T5 log request')
        stamp = datetime.fromisoformat(ready['started']).timestamp()
        rec = history.get(str(path))
        if rec:
            check(rec['worker_pid']==ready['pid'] and rec['device']['uuid']==ready['uuid']
                  and rec['campaign']=='gr1_fresh', 'wrong historical T5 server')
            stop = rec['stop']
        else:
            endpoint=Path(ready['socket']).parent
            check(endpoint in (A/'control',A/'control/t5b'),'invalid T5 endpoint')
            marker = endpoint/'text_ready.json'
            try:
                stop = now if read(marker)==ready else None
            except FileNotFoundError:
                stop = None
        duration = stop-stamp if stop is not None and stop>stamp else None
        summaries[inst] = dict(uuid=ready['uuid'],pid=ready['pid'],birth=ready['birth'],
            log=path.name,logged_requests=n,matched_formal_requests=requested,
            unmatched_log_requests=n-requested,logged_encode_s=total_ns/1e9,formal_encode_s=formal_ns/1e9,
            ready_wall_s=duration,logged_requests_per_wall_s=n/duration if duration else None,
            formal_requests_per_wall_s=requested/duration if duration else None)
    check(not any(claims.values()),'missing T5 service log')
    return summaries, skipped


def verify_all():
    """Check a snapshot of formal rows. A running pilot with zero formal rows is valid."""
    code = {name:sha(A/'src'/name) for name in ('textserver19.py','request19.py')}
    files = sorted((A/'results'/DOMAIN).glob('*/rows/*.json'))
    counts,claims,servers,metrics = _rows(files,code)
    logs,skipped = _logs(claims,servers,code['textserver19.py'],time.time())
    check(sum(s['matched_formal_requests'] for s in logs.values())==counts['remote_requests'],
          'GR1 remote coverage mismatch')
    return dict(status='PASS',domain=DOMAIN,round='gr1_fresh',rows=len(files),
                remote_rows=counts['remote_rows'],local_rows=counts['local_rows'],
                remote_requests=counts['remote_requests'],local_requests=counts['local_requests'],
                independent_hash_matches=counts['independent_hash_matches'],
                timings={k:_stats(v) for k,v in metrics.items()},servers=logs,
                logs_without_ready=skipped,
                notes=['Formal rows only. Unmatched server requests can include pilots, gates or unfinished rows.',
                       'The logged digest covers context and mask together. Component hashes also use independent references where available.',
                       'Policy queue starts after T5. Round trip minus encode includes server wait and transport.',
                       'Server wall throughput uses whole seconds for the ready timestamp.'])


if __name__=='__main__':
    print(json.dumps(verify_all(),sort_keys=True,allow_nan=False))
