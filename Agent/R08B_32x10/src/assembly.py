"""Strict immutable assembly manifests. Entry is restricted to the leased runner."""
from pathlib import Path
import hashlib
import traceback

from journal import hashobj, locked_asset, encode, decode
from paths import specs, expected, physical, need


def _digest(t):
    import torch
    t = t.detach()
    need(t.device.type == 'cpu' and t.layout == torch.strided, 'CPU dense audit only')
    return hashlib.sha256(memoryview(t.contiguous().reshape(-1).view(torch.uint8).numpy())).hexdigest()


def _meta(t):
    return dict(shape=list(t.shape), dtype=str(t.dtype), sha256=_digest(t))


def _lease():
    from runner import permit
    permit()


def _interfaces(video, action, projection, count):
    need(projection.in_features == 8 and projection.out_features == 4096, 'proprio interface')
    need(action.action_dim == 7 and action.hidden_dim == 512 and video.hidden_dim == 1536, 'tower widths')
    for expert in (video, action):
        blocks = expert.blocks
        need(len(blocks) == len(set(map(id,blocks))) == count, 'physical block count')
        need((expert.num_heads, expert.attn_head_dim) == (12,128), 'KV shape')
        for block in blocks:
            att = block.self_attn
            need(att.num_heads == block.num_heads == 12 and att.attn_head_dim == 128, 'KV heads')
            need(all(t.weight.shape == (1536, expert.hidden_dim) for t in (att.q,att.k,att.v)), 'QKV')
    return dict(heads=12, head_dim=128, action=7, state=8, embedding=4096, video=1536, hidden=512)


class _Table:
    def __init__(self, name, model):
        self.name = name
        self.all = model.state_dict(keep_vars=True)
        self.consumed = set()
        self.dest_keys = set()
        self.raw_ptrs = {}
        self.rows = []
        self.constants = {}
        need(not model.training and all(not p.requires_grad for p in model.parameters()), 'trainable')
        ps = list(model.parameters())
        need(len({p.data_ptr() for p in ps}) == len(ps), 'unexpected tied physical parameters')

    def component(self, role, module, raw, prefix, targets, *, source=None, names=None):
        """Each physical tensor appears once with *all* loaded state-dict aliases."""
        import torch
        actual = module.state_dict(keep_vars=True)
        need(actual and set(actual) == set(raw), ('strict',role,sorted(set(actual)^set(raw))))
        for k in sorted(actual):
            if len(self.rows) % 128 == 0:
                _lease()
            a, b = raw[k], actual[k]
            need(torch.is_tensor(a) and a.shape == b.shape and b.device.type == 'cpu', (role,k))
            need(b.dtype == torch.float32 and torch.isfinite(b).all().item(), ('dtype or finite',role,k))
            aliases = [t+'.'+k for t in targets]
            for t in aliases:
                need(self.all[t] is b and t not in self.consumed, ('unresolved alias',t))
                self.consumed.add(t)
            destination = role+'.'+k
            need(destination not in self.dest_keys, destination)
            self.dest_keys.add(destination)
            key = prefix+(names[k] if names else k)
            raw_meta = _meta(a)
            loaded = _meta(b)
            if a.dtype == b.dtype:
                need(raw_meta == loaded, ('changed tensor',key))
            else:
                need(_digest(a.to(b.dtype)) == loaded['sha256'] and
                     _digest(b.to(a.dtype)) == raw_meta['sha256'], ('lossy cast',key))
            ptr = (a.data_ptr(),a.dtype,tuple(a.shape),tuple(a.stride()))
            # Keep a reference to the raw state in caller until this source is finished.
            previous = self.raw_ptrs.setdefault(ptr, key)
            self.rows.append(dict(source=source or self.name, key=key, role=role,
                                  mapped=destination, state_dict=aliases, shape=raw_meta['shape'],
                                  dtype=raw_meta['dtype'], sha256=raw_meta['sha256'],
                                  source_alias=previous if previous != key else None,
                                  loaded=loaded, result='strict_exact', used=role!='parent_action'))

    def finalize(self, video, action):
        need(self.consumed == set(self.all), ('unmapped state',sorted(set(self.all)-self.consumed)))
        for side, values in (('vision',video.freqs), ('action',[action.freqs])):
            self.constants[side+'_rope'] = [_meta(t) for t in values]
        data = b''.join(encode(row)+b'\n' for row in self.rows)
        path = 'weights/'+self.name+'.tensors.jsonl'
        locked_asset(path,data)
        return dict(path=path, sha256=hashlib.sha256(data).hexdigest(),
                    tensors=len(self.rows), nonpersistent=self.constants)


def _official(audit):
    import torch
    from loopedwam.models.elastic import load_elastic
    e = audit['files']['E']['path']
    vae = audit['files']['VAE']['path']
    model, payload = load_elastic(e,vae,device='cpu')
    par = model.parent
    video, action = par.video_expert, model.student_action
    need(video is par.mot.mixtures['video'] is model.student.mixtures['video'], 'E video identity')
    need(par.action_expert is par.mot.mixtures['action'] and action is model.student.mixtures['action']
         and par.action_expert is not action, 'E student action identity')
    for mot in (par.mot, model.student):
        need([i for stage,i in mot.virtual_schedule()] == physical('E',4), 'E block view')
    interface = _interfaces(video, action, par.proprio_encoder, 12)
    table = _Table('E',model)
    seen = set()
    for side, module, aliases, role in (
            ('video',video,['parent.video_expert','parent.mot.mixtures.video','student.mixtures.video'],'vision'),
            ('action',par.action_expert,['parent.action_expert','parent.mot.mixtures.action'],'parent_action')):
        prefix = 'mixtures.'+side+'.'
        raw = {k[len(prefix):]:v for k,v in payload['mot'].items() if k.startswith(prefix)}
        seen.update(prefix+k for k in raw)
        table.component(role, module, raw, 'mot.'+prefix, aliases)
    need(seen == set(payload['mot']), 'unmapped E mot keys')
    table.component('action',action,payload['student_action'],'student_action.',['student.mixtures.action'])
    table.component('step_condition',model.step_condition,payload['step_condition'],'step_condition.',['step_condition'])
    table.component('proprio',par.proprio_encoder,payload['proprio_encoder'],'proprio_encoder.',['parent.proprio_encoder'])
    rows = {r['mapped']:r for r in table.rows}
    for r in table.rows:
        if r['role'] == 'action':
            other = rows['parent_'+r['mapped']]
            r['matches_parent_copy'] = other['loaded'] == r['loaded']
            r['aliases_parent_source'] = r['source_alias'] == other['key']
    _lease()
    raw = torch.load(vae,map_location='cpu',weights_only=True)
    prefix = ''
    if 'model_state' in raw:
        raw = raw['model_state']
        prefix = 'model_state.'
    names = {(k if k.startswith('model.') else 'model.'+k):k for k in raw}
    need(len(raw)==len(names), 'ambiguous VAE mapping')
    table.component('vae',par.vae,{k:raw[v] for k,v in names.items()},prefix,['parent.vae'],
                    source='VAE',names=names)
    table.constants['vae_scale'] = [_meta(t) for t in par.vae.scale]
    result = table.finalize(video, action)
    return result, rows, interface


def _p1(audit, e_table, e_rows, interface):
    import torch
    from p1_reference import load_p1
    raw = torch.load(audit['files']['P']['path'],mmap=True,map_location='cpu',weights_only=True)
    model = load_p1(raw)
    need(model.video is model.mot.mixtures['video'] and model.action is model.mot.mixtures['action'],
         'P tower identity')
    need(_interfaces(model.video,model.action,model.proprio_encoder,30)==interface,'M interface')
    table = _Table('P',model)
    seen = set()
    for role, module, target in (
            ('vision',model.video,'mot.mixtures.video'), ('action',model.action,'mot.mixtures.action'),
            ('step_condition',model.step_condition,'step_condition'), ('proprio',model.proprio_encoder,'proprio_encoder')):
        prefix = target+'.'
        sub = {k[len(prefix):]:v for k,v in raw['params'].items() if k.startswith(prefix)}
        seen.update(prefix+k for k in sub)
        table.component(role,module,sub,'params.'+prefix,[target])
    need(seen == set(raw['params']),'unmapped P keys')
    result = table.finalize(model.video,model.action)
    for role in ('vision_rope','action_rope'):
        need(result['nonpersistent'][role] == e_table['nonpersistent'][role], ('RoPE',role))
    mapping = physical('E',4)
    p_rows = {r['mapped']:r for r in table.rows}
    mapped = set()
    for key,p in p_rows.items():
        parts = key.split('.')
        if parts[1] == 'blocks':
            parts[2] = str(mapping[int(parts[2])])
        other = '.'.join(parts)
        mapped.add(other)
        e = e_rows[other]
        need(p['shape']==e['shape'] and p['loaded']['dtype']==e['loaded']['dtype'], ('shape',key))
    need(mapped=={k for k,r in e_rows.items() if r['role'] in ('vision','action','step_condition','proprio')},
         'incomplete 30-block view')
    shared = {k:dict(E=e_rows[k]['loaded'],P=p_rows[k]['loaded']) for k in sorted(p_rows)
              if p_rows[k]['role']=='proprio'}
    need(set(shared)=={'proprio.weight','proprio.bias'}, 'unassigned shared condition')
    rule = 'identical' if all(r['E']==r['P'] for r in shared.values()) else 'action'
    locked_asset('weights/shared_condition.json', encode(dict(shared_condition=rule,comparison=shared)))
    return result, rule


def assemble(audit):
    """Return manifests keyed by ID. If P fails, retain E-only eligibility and log details."""
    import assets
    assets.permit()
    _lease()
    frozen = assets.read('plans/assets.common.json')
    need(all(audit[k] == frozen[k] and audit['files'][k] == frozen['files'][k]
             for k in ('E','VAE','text','stats')), 'unverified E assets')
    import torch
    with torch.inference_mode():
        e_table,e_rows,interface = _official(audit)
        tables = dict(E=e_table)
        rule = 'P unavailable'
        try:
            need(audit.get('P') and audit.get('p_error') is None, audit.get('p_error') or 'P unavailable')
            need(audit == assets.read('plans/assets.json'), 'P asset lock')
            _lease()
            tables['P'],rule = _p1(audit,e_table,e_rows,interface)
        except Exception as exc:
            _lease()
            error = dict(blocked=['M1','M2','M3'], stage='assembly', error=repr(exc),
                         traceback=traceback.format_exc())
            locked_asset('review/P-assembly-'+hashobj(error)+'.json', encode(error))
            print('P1 assembly blocked', repr(exc),flush=True)
    manifests = {}
    for name,spec in specs().items():
        v,a = spec['vision'],spec['action']
        uses_p = 'P' in (v,a)
        if uses_p and 'P' not in tables:
            continue
        proprio = a if rule == 'action' else 'E'
        sources = ['E','VAE','stats','text']+(['P'] if uses_p else [])
        data = dict(id=name, spec=spec, vision=v, action=a, step_condition=a, proprio=proprio,
                    shared_condition=rule, vae='VAE', interface=interface,
                    sources={k:{f:audit['files'][k][f] for f in ('path','resolved','sha256')} for k in sources},
                    tables={k:tables[k] for k in ('E','P') if k in sources},
                    logical_30=dict(vision=physical(v,4),action=physical(a,4)),
                    trace=expected(spec), text_cache_sha256=audit['environment']['text_cache_sha256'],
                    roles=dict(vision=v,action=a,step_condition=a,proprio=proprio,vae='VAE'),
                    disabled=['parent_action'])
        path = Path('weights', name+'.json')
        if not uses_p and path.exists():
            # P may become available later. Never mutate the E-only manifest or source selection.
            previous = decode(path.read_bytes())
            if 'P unavailable' in (rule,previous.get('shared_condition')):
                data['shared_condition'] = previous['shared_condition']
        locked_asset(path,encode(data))
        manifests[name] = data
    _lease()
    return manifests

