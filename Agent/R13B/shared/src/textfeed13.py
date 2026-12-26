from super13 import *
def run():
    assert TWIN and (R/'prepared.json').exists()
    (R/'textfeed.pid').write_text(str(os.getpid()))
    total=math.ceil(read(P/'text.json')['size']/128)
    while running('super') and not (R/'stop').exists():
        if maybe(R/'text.json',{}).get('written',0)>=total:return
        if not any((OUT/b/'run/training_wait').exists() for b in DOMAINS) and running('super') and (R/'job.json').exists() and read(R/'job.json')['kind'] in ['gates','g4','train']:
            try:
                with locked(R/'feed.lock',False):
                    if supply(True):continue
            except BlockingIOError:pass
        time.sleep(65)
if __name__=='__main__':
    with locked(R/'textfeed.lock',False):run()
