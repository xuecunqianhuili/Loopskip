"""Adversarial schema checks using in-memory copies of real committed R12A records."""
from base12 import *
import numpy as np
from unittest.mock import patch
from router_data import _load, X_FIELDS,WIDTHS
from shards12 import records
from contextlib import contextmanager
def test(version,fast):
    m=read(next(p for p in records(version) if p.name.startswith('dev-')))
    x=m['files']['features'];label=m['files']['y'+fast]
    shard=dict(first=m['first'],end=m['end'],features=x,labels=label,count=m['count'])
    header=dict(version=version,fast=fast,slow='S',splits=dict(dev=[shard]),counts=dict(dev=m['count']),fields=X_FIELDS,widths=WIDTHS)
    def sample():return list(_load('dev',header))[0]
    X,y=sample()
    orig=np.load
    @contextmanager
    def altered(p,**kw):
        with orig(p,**kw) as z:
            if p not in (OUT/x['path'],OUT/label['path']):yield z;return
            values=dict(z)
            if p==OUT/label['path']:
                for k in values:values[k]=values[k][::-1]
                if case=='duplicate':values['key'][1]=values['key'][2]
                if case=='wrong':values['key'][1]=b'bad-key'
            if p==OUT/x['path']:
                if case=='future_numeric':values['next_action']=np.ones((len(X),7))
                if case=='side_channel':values['seed']=np.arange(len(X))
                if case=='bad_text':values['text'][0,0]=float('nan')
            yield type('Bundle',(dict,),{'files':list(values)})(values)
    result={}
    with patch('numpy.load',altered):
        for case in ('permuted','duplicate','wrong','future_numeric','side_channel','bad_text'):
            if case=='permuted':
                a,b=sample()
                assert X.tobytes()==a.tobytes() and y.tobytes()==b.tobytes()
                result[case]='bitwise'
            else:
                try:sample()
                except (ValueError,AssertionError):result[case]='rejected'
                else:raise AssertionError(case)
    shard['labels']=m['files']['audit_y'+fast]
    try:sample()
    except ValueError:result['audit42']='rejected'
    else:raise AssertionError('audit entered')
    return result
if __name__=='__main__':
    state=read('STATUS.json');v=state['current_version']
    result={r:test(v,r) for r in state['routes'][1:]}
    print(result)
    save(OUT/'checks'/v/('loader-negative-'+state['routes']+'.json'),result)
