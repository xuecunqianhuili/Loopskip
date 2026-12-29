"""Single-request GR1 PromptEncoder service. Supervisors can import ready() without torch."""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import socket
import stat
import struct
import sys
import threading
import time

from base19 import A, R13, check, now, read, sha, sig, signed, write


CONTROL = A/'control'
SOURCE = sha(Path(__file__))
DOMAIN = 'robocasa_gr1'
MAGIC = b'R19AT5v1'
HELLO = struct.Struct('!8s16s16s')       # instance, one-use connection challenge
REQUEST = struct.Struct('!8s16sI')      # challenge, UTF-8 byte count
RESPONSE = struct.Struct('!8s16sQQ32s32s')  # challenge, id, ns, input and output SHA256
CREDENTIALS = struct.Struct('3i')
MAX_PROMPT = 65536
CONTEXT_BYTES = 128*4096*2
PAYLOAD = CONTEXT_BYTES+128
TIMEOUT = 30.0


def _birth(pid):
    fields = Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
    check(fields[0] not in ('Z','X','x'), 'dead T5 process')
    return fields[19]


def _private(path, kind):
    st = path.lstat()
    check(kind(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o077,
          'non-private T5 endpoint')
    return st


def _socket_path(instance):
    check(re.fullmatch('[a-f0-9]{32}', instance), 'invalid T5 instance')
    return CONTROL/('t5-'+instance[:12]+'.sock')


def _stopped(instance):
    return (CONTROL/'stop_text').exists() or (CONTROL/('stop_text.'+instance)).exists()


def ready():
    """Live, local, same-code service descriptor, or None during shutdown/restart."""
    try:
        _private(CONTROL, stat.S_ISDIR)
        marker = CONTROL/'text_ready.json'
        check(_private(marker,stat.S_ISREG).st_size < 16384, 'invalid T5 metadata')
        rec = read(marker)
        path = _socket_path(rec['instance'])
        if (_stopped(rec['instance']) or rec['entry'] != SOURCE or rec['domain'] != DOMAIN
                or rec['socket'] != str(path) or type(rec['pid']) is not int or rec['pid'] <= 1
                or _birth(rec['pid']) != rec['birth'] or _private(path,stat.S_ISSOCK).st_ino != rec['inode']):
            return None
        return rec
    except (OSError,ValueError,TypeError,KeyError,IndexError):
        return None


def _peer(sock):
    raw = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, CREDENTIALS.size)
    pid, uid, _ = CREDENTIALS.unpack(raw)
    check(uid == os.getuid() and pid > 1, 'unexpected T5 peer')
    return pid


def _deadline(sock, end):
    remaining = end-time.monotonic()
    if remaining <= 0:
        raise TimeoutError('T5 request timed out')
    sock.settimeout(remaining)


def _receive(sock, size, end):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        _deadline(sock,end)
        count = sock.recv_into(view)
        if not count:
            raise EOFError('short T5 frame')
        view = view[count:]
    return data


def _encode(encoder, prompt):
    import torch
    check(encoder.cache_dir is None and not encoder.memo, 'unexpected T5 cross-request state')
    try:
        start = time.monotonic_ns()
        pair = encoder(prompt)
        elapsed = time.monotonic_ns()-start
        check(len(encoder.memo)==1 and encoder.memo[prompt] is pair, 'missing fresh T5 invocation')
    finally:
        encoder.memo.clear()
    context, mask = pair
    check(context.shape==(128,4096) and context.dtype==torch.bfloat16 and
          mask.shape==(128,) and mask.dtype==torch.bool and
          all(v.device.type=='cpu' and v.is_contiguous() for v in pair), 'invalid T5 output layout')
    check(bool(mask.any()) and bool(torch.isfinite(context).all()), 'invalid T5 output values')
    payload = b''.join(v.view(torch.uint8).numpy().tobytes() for v in pair)
    check(len(payload)==PAYLOAD, 'invalid T5 byte count')
    return payload, elapsed


def _accept(sock, instance):
    """One challenge per accepted socket. No request can be replayed on a second socket."""
    sender = _peer(sock)
    nonce = secrets.token_bytes(16)
    end = time.monotonic()+min(5.0,TIMEOUT)
    _deadline(sock,end)
    sock.sendall(HELLO.pack(MAGIC,bytes.fromhex(instance),nonce))
    magic, echo, length = REQUEST.unpack(_receive(sock,REQUEST.size,end))
    check(magic==MAGIC and echo==nonce and 0<length<=MAX_PROMPT, 'invalid T5 request')
    data = _receive(sock,length,end)
    return sender, nonce, data.decode('utf-8'), hashlib.sha256(data).digest()


def _respond(sock, encoder, request, index):
    sender, nonce, prompt, prompt_digest = request
    payload, elapsed = _encode(encoder,prompt)
    digest = hashlib.sha256(payload).digest()
    print('T5',index,sender,nonce.hex(),elapsed,prompt_digest.hex(),digest.hex(),flush=True)
    sock.settimeout(TIMEOUT)
    sock.sendall(RESPONSE.pack(MAGIC,nonce,index,elapsed,prompt_digest,digest))
    sock.sendall(payload)


def _serve(encoder, metadata, instance):
    path = _socket_path(instance)
    marker = CONTROL/'text_ready.json'
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as server:
        server.bind(str(path))
        try:
            path.chmod(0o600)
            server.listen(64)
            server.settimeout(0.3)
            rec = dict(metadata, domain=DOMAIN, pid=os.getpid(), birth=_birth(os.getpid()),
                       instance=instance, socket=str(path), inode=path.lstat().st_ino,
                       entry=SOURCE, started=now(), protocol=MAGIC.decode(), B=1)
            write(marker,rec)
            print('T5_READY',json.dumps(rec,sort_keys=True),flush=True)
            index = 0
            while not _stopped(instance):
                try:
                    sock, _ = server.accept()
                except socket.timeout:
                    continue
                with sock:
                    try:
                        request = _accept(sock,instance)
                    except (OSError,EOFError,ValueError):
                        continue
                    index += 1
                    try:
                        _respond(sock,encoder,request,index)
                    except (ConnectionError,socket.timeout):
                        # A disconnected caller never causes a replay or an id reuse.
                        continue
                    finally:
                        del request
        finally:
            if marker.exists() and read(marker).get('instance')==instance:
                marker.unlink()
            path.unlink(missing_ok=True)


def _transfer(server, data, timeout):
    end = time.monotonic()+timeout
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
        _deadline(sock,end)
        sock.connect(server['socket'])
        check(_peer(sock)==server['pid'] and _birth(server['pid'])==server['birth'], 'T5 peer mismatch')
        magic, instance, nonce = HELLO.unpack(_receive(sock,HELLO.size,end))
        check(magic==MAGIC and instance.hex()==server['instance'], 'T5 instance mismatch')
        _deadline(sock,end)
        sock.sendall(REQUEST.pack(MAGIC,nonce,len(data))+data)
        header = RESPONSE.unpack(_receive(sock,RESPONSE.size,end))
        magic, echo, index, elapsed, prompt_digest, digest = header
        check(magic==MAGIC and echo==nonce and prompt_digest==hashlib.sha256(data).digest()
              and index>0 and elapsed>0, 'T5 response mismatch')
        payload = _receive(sock,PAYLOAD,end)
        check(hashlib.sha256(payload).digest()==digest, 'T5 response checksum mismatch')
    proof = {k:server[k] for k in ('uuid','pid','birth','instance','entry')}
    proof.update(request_id=index,nonce=nonce.hex(),encode_s=elapsed/1e9,
                 prompt_sha256=prompt_digest.hex(),output_sha256=digest.hex())
    return payload, proof


class Client:
    """The surrounding RequestText verifies object identity and clears memo immediately."""
    cache_dir = None

    def __init__(self, timeout=TIMEOUT):
        self.server = ready()
        if self.server is None:
            raise ConnectionError('T5 service unavailable')
        self.timeout = timeout
        self.last = None
        self.memo = {}
        self._index = 0
        self._mutex = threading.Lock()

    def __call__(self, prompt):
        import torch
        with self._mutex:
            check(not self.memo and self.cache_dir is None, 'unexpected T5 client cross-request state')
            self.last = None
            data = prompt.encode('utf-8')
            check(0<len(data)<=MAX_PROMPT, 'invalid T5 prompt size')
            if ready()!=self.server:
                raise ConnectionError('T5 service restarted or stopped')
            start = time.monotonic()
            payload, proof = _transfer(self.server,data,self.timeout)
            proof['round_trip_s'] = time.monotonic()-start
            check(proof['request_id']>self._index, 'repeated T5 request id')
            self._index = proof['request_id']
            # Writable, fresh CPU storage. Neither buffer is retained by the client
            # after RequestText releases the single prompt entry.
            context = torch.frombuffer(payload,dtype=torch.bfloat16,count=128*4096).reshape(128,4096)
            mask = torch.frombuffer(payload,dtype=torch.bool,count=128,offset=CONTEXT_BYTES)
            pair = context, mask
            pieces = memoryview(payload)[:CONTEXT_BYTES], memoryview(payload)[CONTEXT_BYTES:]
            proof['output'] = [dict(dtype=str(v.dtype),shape=list(v.shape),sha256=hashlib.sha256(b).hexdigest())
                               for v,b in zip(pair,pieces)]
            self.last = proof
            self.memo[prompt] = pair
            return pair


def _native(uuid):
    import torch
    import policy13 as policy
    from loopedwam.data.text import PromptEncoder

    check(torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==uuid,
          'T5 physical device mismatch')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    gates = A/'checks'/DOMAIN
    gate = read(gates/'gates'/(uuid+'.json'))
    proof = signed(gates/'request_gates'/(uuid+'.json'))
    check(proof['status']==gate['status']=='PASS' and proof['uuid']==gate['device']['uuid']==uuid
          and proof['actual']==sig(gate) and gate['domain']==DOMAIN, 'T5 device gate mismatch')
    manifest = R13/'review/wan.sha256'
    check(sha(manifest)=='c2329423a985428dca220c3e3c8e27b82b8abbcc17d4fe488b54149254e02b89',
          'Wan manifest mismatch')
    code = read(A/'signatures/weights.json')['code']
    for rel in ('data/text.py','models/wan_video_text_encoder.py'):
        path = policy.OFFICIAL/'src/loopedwam'/rel
        check(sha(path)==code[str(path)], 'native T5 code mismatch')
    for line in manifest.read_text().splitlines():
        expected, name = line.split()
        if name!='Wan2.1_VAE.pth':
            check(sha(policy.WAN/name)==expected, 'T5 asset checksum mismatch')
    encoder = PromptEncoder(policy.WAN, device, cache_dir=None)
    policy.load_streaming_t5(encoder,device,resident=True)
    params = list(encoder.encoder.parameters())
    size = sum(x.numel()*x.element_size() for x in params)
    check(size>10*1024**3 and all(x.dtype==torch.bfloat16 and x.device==device and not x.requires_grad
                                 for x in params), 'invalid BF16 T5 residency')
    return encoder, dict(uuid=uuid, gate=sig(gate), wan_sha256=sha(manifest), loader=sha(policy.__file__),
                         t5_bytes=size, memo=False)


def main(job):
    os.umask(0o077)
    check(job['domain']==DOMAIN and job['stage']=='text' and os.environ.get('R19A_LEASE'), 'T5 job scope')
    _private(CONTROL,stat.S_ISDIR)
    instance = secrets.token_hex(16)
    # A process-lifetime abstract address prevents duplicate loaders before CUDA
    # initialization. It has no listener and is automatically released on exit.
    name = hashlib.sha256(os.fsencode(CONTROL.resolve())).hexdigest()
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as unique:
        unique.bind(b'\0r19a-t5-'+name.encode())
        if not _stopped(instance):
            encoder, metadata = _native(os.environ['CUDA_VISIBLE_DEVICES'])
            if not _stopped(instance):
                _serve(encoder,metadata,instance)


if __name__=='__main__':
    main(json.loads(sys.argv[1]))
