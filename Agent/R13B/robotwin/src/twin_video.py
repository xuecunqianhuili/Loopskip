"""Online CPU audit of every AV1 stream's sample count, timing table and payload extent."""
import collections,struct,hashlib,time,json,os
from twin_index import OUT,INFO,CAMERAS,episode_path,put,sha

def u(b,o):
    return struct.unpack_from('>I',b,o)[0]

def boxes(b):
    offset=0
    while offset<len(b):
        n=u(b,offset)
        assert n>=8 and offset+n<=len(b)
        yield b[offset+4:offset+8],b[offset+8:offset+n]
        offset+=n

def audit(path,n):
    with path.open('rb',buffering=0) as f:
        size=os.fstat(f.fileno()).st_size
        header=f.read(48)
        assert header[4:8]==b'ftyp' and header[44:48]==b'mdat'
        offset=40+u(header,40)
        assert 48<offset<size and size-offset<200000
        f.seek(offset)
        tail=f.read()
    moov=dict(boxes(tail))[b'moov']
    trak=dict(boxes(moov))[b'trak']
    mdia=dict(boxes(dict(boxes(trak))[b'mdia']))
    md=mdia[b'mdhd']
    assert (u(md,12),u(md,16))==(12800,256*n)
    st=dict(boxes(dict(boxes(mdia[b'minf']))[b'stbl']))
    assert b'ctts' not in st and struct.unpack('>4I',st[b'stts'])==(0,1,n,256)
    sz=st[b'stsz']
    assert u(sz,8)==n and u(sz,4)==0
    sizes=struct.unpack_from('>'+str(n)+'I',sz,12)
    assert min(sizes)>0 and sum(sizes)==offset-48
    assert st[b'stsd'][12:16]==b'av01' and struct.unpack_from('>HH',st[b'stsd'],40)==(640,480)
    co,sc=st[b'stco'],st[b'stsc']
    count=u(co,4)
    assert count>=1 and u(co,8)==48
    groups=list(struct.iter_unpack('>III',sc[8:]))
    assert len(groups)==u(sc,4) and groups[0][0]==1
    j=0; pos=48
    for ix,(start,samples,kind) in enumerate(groups):
        stop=groups[ix+1][0] if ix+1<len(groups) else count+1
        assert start<stop and kind==1
        for chunk in range(start,stop):
            assert pos==u(co,4+chunk*4)
            pos+=sum(sizes[j:j+samples]);j+=samples
    assert j==n and pos==offset
    return size,hashlib.sha256(header+tail).digest()
def main():
    index=json.loads((OUT/'plans/index.json').read_text())
    lengths=index['lengths']; signature=sha(OUT/'plans/index.sha256.json')
    total=0; t=time.monotonic(); allh=hashlib.sha256()
    rates=[]
    for lo in range(0,len(lengths),550):
        block=OUT/'checks/video'/f'{lo:06d}.json'
        block.parent.mkdir(exist_ok=True)
        if block.exists():
            row=json.loads(block.read_text())
            assert row['index']==signature
        else:
            h=hashlib.sha256(); nbyte=0; ratios=[[],[]]
            for e in range(lo,lo+550):
                for k in CAMERAS:
                    path=episode_path(e,k)
                    try:
                        size,digest=audit(path,lengths[e])
                    except Exception:
                        print('invalid stream',path,lengths[e],flush=True)
                        raise
                    if k==CAMERAS[0]:ratios[int(e%550>=50)].append(size/lengths[e])
                    nbyte+=size;h.update(digest)
            row=dict(index=signature,range=[lo,lo+550],bytes=nbyte,moov_and_header_sha256=h.hexdigest(),
                     task=index['strata'][lo].split('/')[0],mean_bytes_head_frame=[sum(a)/len(a) for a in ratios])
            put(block,row)
        rates.append(row)
        total+=row['bytes'];allh.update(bytes.fromhex(row['moov_and_header_sha256']))
        print('video metadata',lo+550,round(time.monotonic()-t,3),row['task'],row['mean_bytes_head_frame'],flush=True)
    put(OUT/'checks/videos.json',dict(index=signature,videos=len(lengths)*3,logical_frames=sum(lengths)*3,bytes=total,
        aggregate_header_sha256=allh.hexdigest(),resolution=[480,640],time_base='1/12800',pts_stride=256,fps=50,
        mode_evidence=rates))
if __name__=='__main__':main()
