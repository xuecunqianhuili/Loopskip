import sys
from evalproto import *
def enqueue(fileid,**spec):
    atomic(Path('plans/queue')/(fileid+'.json'),dict(spec=spec,signature=canonical(spec)))
    print(fileid,spec['type'],len(spec.get('waves',[])))
def waves(name,cases,indices,stage='dev'):
    enqueue(name,type='waves',stage=stage,cases=cases,waves=indices)
if __name__=='__main__':
    name,stage,case,indices=sys.argv[1:]
    if stage in ['dev','independent']:w=[4*i+j for j in map(int,indices.split(',')) for i in range(40)]
    elif stage=='formal':w=list(range(500))
    else:w=list(range(0,160,20))
    waves(name,case.split(','),w,stage)
