"""Static block traversal. Adapter supplies native projection, attention and expert block calls."""
from paths import need,validate_trace,require_grid

def blocks(src,k):
    if src=='P':
        need(k==4,'P depth')
        yield from range(30)
        return
    need(src=='E' and k in (2,4,5,6),'E depth')
    for i in range(6*k+6):
        yield i if i<3 else 3+(i-3)%6 if i<6*k+3 else i-6*k+6

def route(kv,rounds,i):
    end=3+6*len(rounds)
    need(type(i) is int and 0<=i<end+3,'action index')
    if i<3:return i
    if i>=end:return 3+6*kv+i-end
    a,b=divmod(i-3,6)
    s=rounds[a]
    need(type(s) is int and 1<=s<=kv,'visual round')
    return (s-1)*6+3+b

class Trace:
    """Trace actual module identities, including repeated references, and K/V provenance."""
    def __init__(self,v,a):
        self.vis={id(m):i for i,m in enumerate(v)}
        self.act={id(m):i for i,m in enumerate(a)}
        need(len(self.vis)==len(v) and len(self.act)==len(a),'unexpected physical alias')
        self.trace=dict(vision=[],steps=[])
        self.cache=[];self.key={};self.value={}
    def write(self,module,k,v):
        need(id(k) not in self.key and id(v) not in self.value,'reused KV')
        self.trace['vision'].append(self.vis[id(module)])
        self.key[id(k)]=self.value[id(v)]=len(self.cache)
        self.cache.append((k,v))
    def step(self):
        self.trace['steps'].append(dict(action=[],slots=[],vision=[]))
    def read(self,module,k,v):
        slot=self.key[id(k)]
        need(slot==self.value[id(v)],'KV not from same layer')
        row=self.trace['steps'][-1]
        row['action'].append(self.act[id(module)])
        row['slots'].append(slot)
        row['vision'].append(self.trace['vision'][slot])

def forward(x,adapter,obs,noise):
    """No model state or intermediate KV survives the request."""
    trace=Trace(adapter.vision,adapter.action)
    times,deltas,d=adapter.grid(x['n'])
    require_grid(x,times,deltas,d)
    h,context=adapter.inputs(obs)
    for i in blocks(x['vision'],x['kv']):
        m=adapter.vision[i]
        h,k,v=adapter.visual_call(m,h,context)
        trace.write(m,k,v)
    state=noise
    for t,dt,condition,ka,rounds in zip(times,deltas,d,x['ka'],x['read'],strict=True):
        trace.step()
        h=adapter.action_input(state,context,t,condition)
        for j,i in enumerate(blocks(x['action'],ka)):
            slot=route(x['kv'],rounds,j)
            need(0<=slot<len(trace.cache),'slot')
            k,v=trace.cache[slot]
            m=adapter.action[i]
            trace.read(m,k,v)
            h=adapter.action_call(m,h,context,k,v)
        state=adapter.euler(state,h,t,dt,condition)
    validate_trace(x,trace.trace)
    return state,trace.trace

class Synthetic:
    """Tiny host-only model for wiring tests. No checkpoint or framework required."""
    def __init__(self,x):
        self.vision=[object() for i in range(30 if x['vision']=='P' else 12)]
        self.action=[object() for i in range(30 if x['action']=='P' else 12)]
    def grid(self,n):return [1-i/n for i in range(n)],[-1/n]*n,[1/n]*n
    def inputs(self,obs):return obs,None
    def visual_call(self,m,h,c):
        h=h+self.vision.index(m)+1
        return h,[h],[h+1]
    def action_input(self,state,c,t,d):return state+t+d
    def action_call(self,m,h,c,k,v):return h+self.action.index(m)+k[0]-v[0]
    def euler(self,state,h,t,dt,d):return state+dt*h
