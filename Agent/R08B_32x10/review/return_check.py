"""Compare the rendered Markdown with audited summary, costs, and paired results."""
import csv,re
from guard import read,atomic,digest,P,now
s=P('return.md').read_text()
receipt=read('review/return_receipt.json')
assert receipt['sha256']==digest('return.md')
assert not P('return.md').samefile('RETURN.md')
rows=[[v.strip() for v in l.strip('|').split('|')] for l in s.splitlines() if l.startswith('| ')]
sc={r['id']:r for r in csv.DictReader(open('results/summary.csv'))}
timers={r['id']:r for r in csv.DictReader(open('results/latency.csv'))}
raw={(r['pair'].replace('-','−'),'Long' if r['scope']=='long' else '全量'):r for r in csv.DictReader(open('results/paired.csv')) if r['scope'] in ('all','long')}
summary={};pairs={};observed=set()
for a in rows:
    if a[0] in sc and len(a)==18:
        assert a[0] not in summary
        summary[a[0]]=a
        r=sc[a[0]]
        assert a[7:12]==[r[k] for k in ('spatial','object','goal','long','success')]
        assert a[12]==f"{float(r['pct']):.2f}%"
        assert [int(u) for u in a[13:15]]==[int(r[k]) for k in ('net_A4','net_M1')]
        assert a[-1]==r['gap_1950']+'/'+r['gap_1970']
    if a[0] in sc and len(a)==9:
        r=timers[a[0]]
        observed.add(a[0])
        for index,prefix in [(1,'b4'),(2,'request'),(3,'b1')]:
            if prefix=='b1' and receipt['scope']=='B4':assert a[index]=='待测'
            else:assert a[index]=='/'.join(f"{float(r[prefix+'_ms_'+k]):.2f}" for k in ('p50','p95'))
    if tuple(a[:2]) in raw:
        key=tuple(a[:2]);assert key not in pairs
        r=raw[key];pairs[key]=a
        assert a[2]==r['candidate']+'/'+r['control'] and a[4]==r['both_success']+'/'+r['both_failure']
        assert a[5]==r['W']+'/'+r['L'] and int(a[6])==int(r['net'])
        assert a[9]==f"{float(r['p']):.5f}"
        assert a[10]==(f"{float(r['holm_p']):.4f}" if r['holm_p'] else '—')
assert set(sc)==set(summary)==observed and len(sc)==17 and set(pairs)==set(raw) and len(raw)==82
links=re.findall(r'\]\(([^)]+)\)',s)
assert links and all(P(k).is_file() for k in links)
assert digest('review/b4_snapshot/latency.csv')==read('checks/b4_validation.json')['tables']['latency']['sha256']
out=dict(status='PASS',scope=receipt['scope'],checked=now(),report=receipt['sha256'],groups=len(sc),paired_rows=len(pairs),local_links=len(links))
atomic('checks/return_review.json',out)
print(out)
