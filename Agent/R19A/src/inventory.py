from base19 import *
import sys
def inventory():
    hf=read(R13/'review/hf.json')
    print('hf keys',list(hf),flush=True)
    domains={}
    for d in TOTAL:
        p=(ROOT/'checkpoints/LoopedWAM/libero' if d=='libero' else R13/'weights'/('robotwin50' if d=='robotwin' else d))/'LoopedWAM-E'
        w=p/'policy.pt';s=p/'dataset_stats.json'
        wh,sh=sha(w),sha(s)
        expected={f:h for h,f in [r.split() for r in (R13/'review/expected.sha256').read_text().splitlines()]}
        if d=='libero':
            check(wh=='1d47ff90a279570401f5036ea6f8c2ac32a5bd88394a32598f5fa0e8f70ea4b8' and sh=='d5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4',d)
        else:check(all(expected[str(f.relative_to(R13/'weights'))]==h for f,h in [(w,wh),(s,sh)]),d)
        domains[d]=dict(checkpoint=str(w),checkpoint_sha256=wh,stats=str(s),stats_sha256=sh)
        print(d,domains[d],flush=True)
    revision='79fd79721b80dead1a38fca88183164d81d02d54'
    check(hf['sha']==revision and {x['rfilename'] for x in hf['siblings']} >= {d+'/LoopedWAM-E/policy.pt' for d in ['libero','robotwin50','robocasa_gr1']},'hf')
    off=ROOT/'third_git/LoopedWAM'
    rev=subprocess.check_output(['git','-C',off,'rev-parse','HEAD'],text=True).strip()
    check(rev=='51aac2536c4857275a66f0229ad02a1351a5c341','code')
    write(A/'signatures/weights.json',dict(domains=domains,revision=revision,hf=str(R13/'review/hf.json'),hf_sha256=sha(R13/'review/hf.json'),code_revision=rev,code={str(p):sha(p) for p in sorted((off/'src/loopedwam').rglob('*.py'))},vae_sha256=sha(ROOT/'checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth')),seal=True)
    write(A/'signatures/history.json',{d:{p:sha(R13B/d/p) for p in ['plans/index.json','plans/schedule.json','plans/text.json','checkpoints/latest.json','checks/merge.json','checks/G4.json']} for d in OLD},seal=True)
if __name__=='__main__':inventory()
