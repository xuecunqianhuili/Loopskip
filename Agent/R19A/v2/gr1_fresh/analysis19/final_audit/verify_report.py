"""Compare the installed report against the 96 task/route cohorts and signed exports."""
from recount import *
def audit(path):
    assert path.is_file() and path.stat().st_size>25000 and not path.is_symlink()
    doc=path.read_text()
    assert doc.count('\n## ')==10 and '§' not in doc and '待填' not in doc
    assert all(k in doc for k in ('均值','95%','McNemar','7,200','3,456,000','288,000','GL_RGBA32F','倾倒','局数','复现命令','W/L','缺测','51.74','608.1','7 小时 53 分 36 秒','独占','完整性验收'))
    data=read(D/'ledger.json')['raw']
    def lines(section):
        return [[x.strip() for x in y.split('|')[1:-1]] for y in section.splitlines() if y.startswith('| ')]
    main=lines(doc.split('\n## 2　')[0])[2:]
    tt=lines(doc.split('\n## 6　')[1].split('**分组汇总**')[0])[2:]
    assert [k[0] for k in main]==list(C) and len(tt)==24
    for j,c in enumerate(C):
        x=main[j];ledger=data[c]
        accepted=read(R/c/'acceptance.json')
        assert accepted['episodes_sha256']==sha(R/c/'episodes.jsonl') and accepted['episodes_sha256'] in doc
        official=[json.loads(r) for r in (R/c/'episodes.jsonl').read_text().splitlines()]
        assert len(official)==1200 and len(set(r['pairing_key'] for r in official))==1200
        assert {r['id'] for r in official}==set(ledger)
        assert all(ledger[r['id']]['success']==r['success'] and ledger[r['id']]['pair']==r['pairing_key'] for r in official)
        n=sum(a['success'] for a in official)
        t=statistics.mean(a['episode_s']+a['setup_s'] for a in official)
        calls=sum(a['graph_replays'] for a in official)*sum(map(len,slots[c]))
        assert x[1:]==[f'{n} / 1,200',f'{n/12:.2f}%',str(sum(map(len,slots[c]))),f'{calls//1200:,}',f'{calls:,}','缺测','缺测',f'{t:.2f}'],x
        for i,r in enumerate(tt):
            group=[e for e in official if e['cell']==i]
            assert r[0]==f'{i:03}' and len(group)==50
            n=sum(e['success'] for e in group)
            tm=statistics.mean(e['setup_s']+e['episode_s'] for e in group)
            assert r[2+j]==f'{n}（{n*2}%）/ {tm:.2f}'
            d=[data[C[-1]][e['id']]['success']-data['P42'][e['id']]['success'] for e in group]
            assert r[6]==f'{d.count(1)}/{d.count(-1)}' and r[7]==f'{sum(d):+}'
    for key in re.findall(r'§(/home/jmguo/[^§]+)§'.replace('§',chr(96)),doc):assert Path(key).exists(),key
    assert read(D/'recheck.json')['status']=='PASS'
    assert (A/'control/STOP').exists() and not list((A.parent/'control/running').glob('*.json'))
    assert sha(path)==sha(D/'RETURN.md')
    return dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path),sections=10,task_rows=24,verified_task_cells=96,verified_episodes=4800,closed_loop='PASS',b1='MISSING')
if __name__=='__main__':
    dest=A.parents[1]/'RETURN.md'
    audit(D/'RETURN.md')
    if '--install' in sys.argv:
        assert not dest.is_symlink() and sha(dest) in (sha(D/'RETURN.legacy.md'),sha(D/'RETURN.md'))
        with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False,prefix='.report.') as f:
            f.write((D/'RETURN.md').read_bytes());f.flush();os.fsync(f.fileno())
        os.replace(f.name,dest)
        fd=os.open(dest.parent,os.O_DIRECTORY|os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    final=audit(dest)
    dump('published.json',final)
    print(final)
