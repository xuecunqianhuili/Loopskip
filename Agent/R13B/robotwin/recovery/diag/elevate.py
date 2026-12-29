from protocol import *
st=read(R/'eval.json')
pre=st['sig']
assert pre.startswith('79810f79') and st['stage']=='BLOCKED' and 'OutOfMemoryError' in st['why'] and not (root('full',pre)/'C').exists()
with locked(R/'controller.lock',False),locked(R/'monitor.lock',False),locked(R/'eval.lock',False):
    dest=D/'review'/pre
    dest.mkdir(parents=True)
    for f in [R/'eval.json',R/'eval_F.json',D/'STATUS.json',D/'monitor.py',D/'reproduce_commands.sh',D/'watch.sh']:
        shutil.copyfile(f,dest/f.name)
    pair=D/'eval_stream'
    shutil.copytree(HERE,pair)
    def change(path,a,b):
        s=path.read_text()
        assert a in s,a
        path.write_text(s.replace(a,b))
    shutil.copyfile(D/'env_pair.sh',D/'env_stream.sh')
    change(D/'env_stream.sh','/eval_pair:', '/eval_stream:')
    change(pair/'protocol.py','"env_pair.sh"','"env_stream.sh"')
    change(pair/'sim_entry.py','parent/"eval_pair"','parent/"eval_stream"')
    change(pair/'run.py','(5824,7424,2688,3328,5200)','(7488,7424,3072,3328,6784)')
    change(pair/'run.py','if available and gpu[available[0]["id"]]["free_mib"]<payload("cold",peaks)+GUARD:', 'if available and gpu[available[0]["id"]]["free_mib"]<payload("full",peaks)+GUARD:')
    change(pair/'run.py','a,b=pairs[0]', '''a,b=min(pairs,key=lambda x:(x[0]["id"]!=2 and x[1]["id"]!=2,
                            -min(gpu[x[0]["id"]]["free_mib"]-10752,gpu[x[1]["id"]]["free_mib"]-10560)))''')
    change(pair/'run.py','pairs=[(a,b) for a in available for b in available if a!=b and','pairs=[(a,b) for a in available for b in available if a!=b and')
    change(D/'monitor.py','not in (old_sid,sid,','not in (old_sid,sid,"'+pre+'",')
    change(D/'reproduce_commands.sh','/eval_pair/run.py','/eval_stream/run.py')
    for f in ['reproduce_commands.sh','watch.sh']:
        change(D/f,'env_pair.sh','env_stream.sh')
    L.seal(dest/'reason.json',dict(sig=pre,why='T5 uncached instrumented replay required 1.96 GiB while 3.13 GiB allocated. Increase paired allocator 5200 to 6784 MiB. Reserve 7488 plus guard 3072 MiB on policy card.',scored=0))
