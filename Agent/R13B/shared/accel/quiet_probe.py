"""Try each unscored probe once only if there is a visibly quiet non-training GPU."""
from common13 import *
from collections import defaultdict

def quiet():
    rows = cuda_query()
    raw = subprocess.check_output(["nvidia-smi", "pmon", "-s", "u", "-c", "3"], timeout=12, text=True)
    counts = defaultdict(int)
    sm = defaultdict(int)
    for line in raw.splitlines():
        f = line.split()
        if len(f) < 4 or not f[0].isdigit():
            continue
        i = int(f[0])
        if f[3].isdigit():
            sm[i] += int(f[3])
        counts[i] += 1
    safe = [g for g in rows if g['id'] != 2 and counts[g['id']] >= 3 and
            not g['r14c'] and g['free_mib'] >= 26000 and sm[g['id']] <= 45
            and all(job[-1] == "shared" for job in g['jobs'])]
    print(stamp(), "SM estimated across processes", {i:round(sm[i]/3,1) for i in counts},
          "eligible", [g['id'] for g in safe], flush=True)
    return sorted(safe, key=lambda g:-g['free_mib'])

if __name__ == "__main__":
    todo = list(DOMAINS)
    deadline = time.monotonic() + 240
    with locked(OUT/'shared/accel/checks/quiet.lock',False):
        while todo and time.monotonic() < deadline:
            available = quiet()
            if not available:
                time.sleep(35)
                continue
            b = todo.pop(0)
            rc = subprocess.call([str(OUT/'shared/accel/probe.sh'),b,str(available[0]['id'])])
            print(stamp(), b, rc)
        print(stamp(), "unprobed", todo)
