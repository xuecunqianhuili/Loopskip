"""Read-only verification of the closed, corrected GR1 E-F60 run. No R13 writes."""
from base19 import *
import functools
G='robocasa_gr1'
def resumed(d,c):return False  # Historical episodes are excluded by the fresh-start request.
def original():
    return maybe(V1/'gr1_render/verified.json')
def ready():
    return original().get('closed_by_owner') is True
@functools.lru_cache(maxsize=1)
def frozen():
    v=original()
    check(v.get('closed_by_owner') is True and v['sig']==GRSID and v['verified']==v['partial_count']==264,'partial GR1 source')
    check(read(GR/'run/baseline.json')['stage']=='PAUSED' and read(GR/'STATUS.json')['stage']=='PAUSED','R13 reopened')
    src=Path(v['partial_path'])
    check(src==V1/'gr1_render/partial-F60.jsonl' and sha(src)==v['partial_sha256'],'partial ledger')
    data=[json.loads(x) for x in src.read_text().splitlines()]
    records={x['id']:x for x in data}
    check(len(records)==len(data)==264 and not set(records).intersection(v['missing']) and len(v['missing'])==936,'ledger length')
    check(all(x['domain']==G and x['route']=='E-F60' and type(x['success']) is bool for x in data),'route')
    return records
def source():
    v=original()
    frozen()
    return dict(path=v['partial_path'],sha256=v['partial_sha256'],count=v['partial_count'],sig=GRSID)
def check_original(row):
    from episodes19 import key,trial,pair,sim
    k=key(row);x=frozen()[k]
    sf=Path(x['scene_path']);p=Path(x['file'])
    check(p==GR/'results'/GRSID/'C'/(k+'.json') and sha(p)==x['file_sha256'],'GR1 source episode')
    check(sf==sim(G).MANIFEST/'full'/(k+'.json') and sha(sf)==x['scene_sha256'],'GR1 scene')
    s=signed(sf);r=signed(p)
    check(x['scene_digest']==sim(G).check_scene(k,s) and x['pairing_key']==pair(row,s),'GR1 identity')
    check(r['trial']==x['trial']==trial(row,s) and r['sig']==GRSID and r['route']=='C' and r['kind']=='full','GR1 route')
    check(all(r[z]==x[z] for z in ['success','termination','steps','queries','episode_s','planning_s','hardware','producer_pid']),'GR1 outcome')
    return x
