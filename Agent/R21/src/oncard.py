import sys,os
from devices import env_for,occupancy
g=int(sys.argv[1]);assert occupancy(g).get('available_mib',0)>=11000
os.execve(sys.executable,[sys.executable,'-u',*sys.argv[2:]],env_for([g]))
