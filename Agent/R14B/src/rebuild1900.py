"""CPU-only reconstruction in an empty subdirectory. Never schedules a rollout."""
from pathlib import Path
import json,os,sys,re,shutil
import edition1900 as view
import final1900 as final
import audit1900,bench_stats,bench_document
import rev_stats,rev_raw,rev_replay,rev_timing
from status14 import write,D
from edition1900 import read,digest,C,R

def reproduce(name):
    assert __debug__ and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',name)
    receipt=read(C/'acceptance_1900.json')
    sealed=final.verify_tables(receipt)
    delivery=read(C/'delivery_1900.json')
    for file,h in delivery['hashes'].items():assert digest(D/file)==h,file
    assert sealed==delivery['results']
    out=D/'rebuilds'/name
    assert out.resolve()==out
    out.mkdir(parents=True,exist_ok=False)
    results=out/'results'
    checks=out/'checks'
    results.mkdir()
    checks.mkdir()
    # Read the original session, archive and wave evidence. All output from
    # the table builders goes here. Cached receipts must stay byte-equivalent.
    def unchanged(path,payload):
        assert rev_raw.canonical(payload)==rev_raw.canonical(read(path)),str(path)
    rev_raw.save=rev_replay.save=rev_timing.save=unchanged
    rev_stats.RES=results
    def deliver_stats(path,payload):
        assert path==C/'rev_stats.json'
        assert payload['tables']==read(path)['tables']
        write(checks/path.name,payload)
    rev_stats.save=deliver_stats
    rev_stats.build()
    audit1900.PAIRS=results/'paired_1900.csv'
    audit1900.OUT=checks/'closed_1900.json'
    audit1900.run(True)
    bench_stats.RES=bench_document.RES=results
    bench_stats.modules()
    for file,h in sealed.items():assert digest(results/file)==h,file
    # The final formatter uses the logged completion time, not the replay clock.
    def regenerated(file):
        with (results/(file+'.csv')).open() as f:return list(view.csv.DictReader(f))
    view.data=final.data=regenerated
    def report_output(path,value):
        if path==D/'RETURN.md':write(out/'RETURN.md',value)
        else:assert path==C/'delivery_1900.json'
    final.write=report_output
    final.final()
    assert digest(out/'RETURN.md')==delivery['hashes']['RETURN.md']
    for file in ('RETURN_1900.md','STATUS.json','plans','review'):
        (out/file).symlink_to(os.path.relpath(D/file,out))
    for file in ('completion_1900.json','acceptance_1900.json','bench.json','delivery_1900.json'):
        shutil.copyfile(C/file,checks/file)
    # The acceptance receipt refers to the original signed source digests.
    # Preserve the original bytes after comparing the independently rebuilt objects.
    for file in ('closed_1900.json','rev_stats.json'):
        unchanged(C/file,read(checks/file))
        if digest(C/file)!=digest(checks/file):
            (checks/file).rename(checks/('independent_'+file))
            shutil.copyfile(C/file,checks/file)
    write(checks/'rebuild.json',dict(status='PASS',beijing=view.bj(),cpu_only=True,results=sealed,
        output=digest(out/'RETURN.md'),source=digest(C/'delivery_1900.json'),script=digest(Path(__file__))))
    print('Rebuilt',out,len(sealed),'matching CSV hashes.')
if __name__=='__main__':reproduce(sys.argv[1])
