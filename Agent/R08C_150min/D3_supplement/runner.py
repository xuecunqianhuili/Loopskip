import time,os
from guard import read,P
from paths import need
D=read('D3_supplement/deadline.json')
def elapsed():
    return max(time.time()-D['start'],time.monotonic()-D['mono'])
def permit():
    a=read('runtime/permit.json')
    need(a.get('group')==os.getpgrp() and time.monotonic()-a['stamp']<12 and elapsed()<8680,'worker lease or time expired')
    return a
def group_allowed():
    permit()
    need(elapsed()<8400,'new groups closed')
