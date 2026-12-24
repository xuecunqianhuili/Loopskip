"""Dynamic whole-wave queue. Preserve task locality to avoid replaying long simulator reset prefixes."""
class Locality:
    def __init__(self,waves):
        self.runs=[]
        last=None
        for r in waves:
            tasks=tuple((q['suite'],q['task_id']) for q in r['slots'])
            if tasks!=last:self.runs.append([])
            self.runs[-1].append(r['wave'])
            last=tasks
        self.owner={}
    def pop(self,who,q,active):
        available=set(q)
        assert q and len(available)==len(q)
        runs={i:[w for w in run if w in available] for i,run in enumerate(self.runs)}
        runs={i:x for i,x in runs.items() if x}
        self.owner={k:v for k,v in self.owner.items() if k in active and v in runs}
        if who in self.owner:i=self.owner[who]
        else:
            busy=set(self.owner.values())
            free=sorted(set(runs)-busy,key=lambda j:(-len(runs[j]),j))
            if free:
                i=free[0]
            else:
                # Steal a consecutive suffix from a slower process only when all remaining runs have owners.
                i=max(runs,key=lambda j:len(runs[j]))
                block=runs[i]
                if len(block)<=6:return None
                if len(block)>1:
                    piece=block[len(block)//2:]
                    cutoff=self.runs[i].index(piece[0])
                    new=self.runs[i][cutoff:];self.runs[i]=self.runs[i][:cutoff]
                    i=len(self.runs);self.runs.append(new);runs[i]=piece
            self.owner[who]=i
        w=runs[i][0]
        q.remove(w)
        return w
