"""One-shot local report completion. Event-driven, no polling or scheduler access."""
import os,sys,ctypes as C,fcntl,select,struct
from guard import P,ROOT,read,atomic,now,digest
from publish_return import render,check

def watch():
    lib=C.CDLL(None,use_errno=True)
    fd=lib.inotify_init1(os.O_CLOEXEC)
    check(fd>=0,'inotify')
    check(lib.inotify_add_watch(fd,b'.',0x80|0x400|0x800)>=0,'directory watch')
    return fd
def event(fd,name):
    while True:
        data=os.read(fd,65536)
        pos=0
        while pos<len(data):
            wd,mask,cookie,n=struct.unpack_from('iIII',data,pos)
            pos+=16
            current=data[pos:pos+n].split(b'\0',1)[0]
            pos+=n
            if mask&0x4000:return
            check(not mask&(0x400|0x800|0x8000),'directory moved')
            if current==name:return
def main():
    check(P.cwd()==ROOT and not os.environ.get('CUDA_VISIBLE_DEVICES'),'OUT only')
    lock=open('runtime/finish_return.lock','a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fd=watch()
    if sys.argv[1:]==['test']:
        os.close(fd)
        p=P('checks')/('report-notify-'+str(os.getpid()))
        p.mkdir()
        os.chdir(p)
        fd=watch()
        atomic('example.json',dict(kind='inotify self-check'))
        check(bool(select.select([fd],[],[],2)[0]),'atomic rename notification')
        event(fd,b'example.json')
        print('PASS inotify and rename')
        return
    check(sys.argv[1:]==[],'arguments')
    record=dict(pid=os.getpid(),ticks=P('/proc/self/stat').read_text().split()[21],run_id=read('plans/identity.json')['run_id'],
        publisher=digest('review/publish_return.py'),started=now())
    def update(state):
        atomic('runtime/finish_return.json',dict(**record,state=state,updated=now()))
        print(now(),state,flush=True)
    update('WAIT_FOR_COMPLETE')
    while True:
        s=read('STATUS.json')
        check(s['supervisor']['run_id']==record['run_id'],'run changed')
        if s['state']=='COMPLETE':
            check(digest('review/publish_return.py')==record['publisher'],'publisher changed')
            render()
            import runpy
            runpy.run_path("review/return_check.py",run_name="__main__")
            update('PUBLISHED')
            return
        event(fd,b'STATUS.json')
if __name__=='__main__':main()
