"""Supplement the arithmetic B1 means with paired variation in corresponding rounds."""
import hashlib,json,csv,io
from pathlib import Path
import numpy as np
from status14 import write,D
def run():
    evidence=json.loads((D/'checks/b1.json').read_bytes())
    raw=(D/'results/b1_raw.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==evidence['static_sha256']
    data=json.loads(raw)
    samples={}
    for s in data['samples']:
        j=s['round']
        if j<0:continue
        v=s['host_ns']
        assert s['input']==j%4
        samples[s['case'],j]=(v[-1]-v[0])*1e-6
    out=[]
    csv_stats={r['case']:r for r in csv.DictReader((D/'results/b1.csv').open())}
    for c in data['order']:
        ref=csv_stats[c]['reference']
        if ref==c:continue
        d=np.array([samples[ref,i]-samples[c,i] for i in range(100)])
        assert abs(d.mean()-float(csv_stats[c]['delta_ms']))<1e-6
        out.append(dict(route=c,reference=ref,mean_ms=d.mean(),median_ms=np.median(d),p05_ms=np.percentile(d,5),
            p95_ms=np.percentile(d,95),faster_rounds=int((d>0).sum()),n=len(d),forward_mean_ms=d[::2].mean(),
            reverse_mean_ms=d[1::2].mean(),action_delta_ms=float(csv_stats[ref]['action_ms'])-float(csv_stats[c]['action_ms']),
            other_delta_ms=float(csv_stats[ref]['non_action_ms'])-float(csv_stats[c]['non_action_ms'])))
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
    write(D/'results/b1_rounds.csv',buf.getvalue())
if __name__=='__main__':run()
