from base19 import *
import sys
sys.path.append(str(A/'analysis19'))
def protocol(d):
    check(d in TOTAL,d)
    return A/d/'protocol.json'
def dest(d,c):
    check(d in TOTAL and c in CASES,(d,c))
    return A/'results'/d/c
def accepted(d,c):
    return dest(d,c)/'acceptance.json'
def file_info(path):
    return dict(path=str(path),sha256=sha(path))
def complete(d,c,path,expected_sha,reused):
    check(sha(path)==expected_sha,path)
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    check(len(rows)==TOTAL[d] and len({r['id'] for r in rows})==len({r['pairing_key'] for r in rows})==len(rows),'coverage')
    check(all(r['route']=='E-'+c and r['domain']==d and type(r['success']) is bool for r in rows),c)
    proto=read(protocol(d))
    check(proto['status']=='READY','unapproved protocol')
    doc=dict(status='ACCEPTED',domain=d,case=c,method='E-'+c,protocol_version=proto['version'],protocol=file_info(protocol(d)),protocol_sha256=sha(protocol(d)),
        weight=model(d),weight_sha256=model(d)['checkpoint_sha256'],N=2,d=.5,H=32,E=proto['E'],batch=1,path='E-'+c,
        valid=len(rows),denominator=TOTAL[d],successes=sum(r['success'] for r in rows),reused=reused,new=len(rows)-reused,
        episodes=file_info(path),episodes_path=str(path),episodes_sha256=expected_sha)
    if d=='robotwin':
        from dev200 import lock_split
        dev=lock_split()
        doc.update(split=SPLIT,manifest_sha256=dev['manifest_sha256'],manifest_path=str(TW/'manifest.jsonl'),
                   protocol_signature=proto['protocol_signature'],scope='RoboTwin-Dev200 development only')
    doc['signature_sha256']=sig(doc)
    write(accepted(d,c),doc,seal=True)
