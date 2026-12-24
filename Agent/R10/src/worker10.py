"""Only bind R10 case paths and collect the fixed B1 observations. The R09 worker owns the loop."""
import sys
import protocol10
import worker09

def main():
    worker09.CASES=protocol10.CASES
    worker09.model_path=protocol10.model_path
    worker09.spec=protocol10.spec
    worker09.verified=protocol10.verified
    execute09=worker09.execute
    def execute(server,meta,top,wave,pipes,on_first=None,sync=None,journal=None):
        if meta['case']=='C3_42' and wave['wave']==0 and sys.argv[2] in ('repeatA','repeatB'):
            on_first=worker09.save_inputs
        return execute09(server,meta,top,wave,pipes,on_first,sync,journal)
    worker09.execute=execute
    worker09.main(*sys.argv[1:])

if __name__=='__main__':
    main()
