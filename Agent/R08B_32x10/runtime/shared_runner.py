"""Retain the runner, configuration lock and original wave protocol."""
import subprocess
import runner, workload
from paths import need
class Launcher:
    DEVNULL=subprocess.DEVNULL
    STDOUT=subprocess.STDOUT
    @staticmethod
    def Popen(args,**kwargs):
        need(args[2]=='src/worker.py','unexpected worker')
        return subprocess.Popen([*args[:2],'runtime/wait_device.py',*args[3:]],**kwargs)
if __name__=='__main__':
    workload.sp=Launcher
    runner.start()
