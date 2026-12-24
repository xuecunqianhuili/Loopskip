import os,sys,subprocess
from devices import snapshot,env_for
if __name__=='__main__':
    assert os.getenv('TMUX')
    idx=int(sys.argv[1])
    assert idx in snapshot()['eligible']
    os.execve(sys.argv[2],sys.argv[2:],env_for([idx]))
