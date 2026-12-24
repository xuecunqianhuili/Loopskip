from pathlib import Path
import csv,io,hashlib
# The initial R04 cache lacked the two empty intervention/variant columns.
# Recreate the prior CSV order and check the original byte digest.
root=Path(__file__).resolve().parent
old=dict(reversed(line.split()) for line in (root/'logs/before_audit.sha256').read_text().splitlines())
for k,expected in old.items():
    data=(root/k).read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected:
        assert k=='runs.csv'
        rows=list(csv.DictReader(io.StringIO(data.decode())))
        cols=list(rows[0]); cols.remove('intervention');cols.remove('variant')
        ix=cols.index('slot_batches')
        cols[ix:ix]=['intervention','variant']
        f=io.StringIO(newline='')
        w=csv.DictWriter(f,fieldnames=cols)
        w.writeheader();w.writerows(rows)
        data=f.getvalue().encode()
        print('Reconstructed old field order',hashlib.sha256(data).hexdigest())
    assert hashlib.sha256(data).hexdigest()==expected,k
    print(k,'identical content')
