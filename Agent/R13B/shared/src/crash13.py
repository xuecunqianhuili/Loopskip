"""G4 only. Kill the test process at the actual checkpoint publisher's first atomic rename."""
from storage13 import *
import signal
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    assert root.parent==D/'sandbox'
    src=checked(root/read(root/'latest.json')['file'],True)
    assert src['step']==6
    goal=root/'interrupt-test.pt'
    def die(temp,final):
        assert Path(final)==goal and Path(temp).stat().st_size>0
        os.kill(os.getpid(),signal.SIGKILL)
    os.replace=die
    publish(goal,src)
    raise RuntimeError('missed injection')
