"""R17 Gate calibration, driven by the offline R17 supervisor."""
import sys
from learnio17 import locked,rule,read_rule,hashobj,save


def main():
    mode=sys.argv[1]
    assert mode in ('plan','fit','freeze','sandbox')
    if mode=='sandbox':
        import ridge17
        return ridge17.sandbox_child(*sys.argv[2:])
    with locked('fit17_'+mode):
        if mode=='plan':
            spec=rule()
            save('plans/fit_rule.json',dict(status='PASS',spec=spec,signature=hashobj(spec)))
            print('R17 selection locked before label joins',read_rule()['signature'],flush=True)
        elif mode=='fit':
            import ridge17
            ridge17.fit()
        else:
            import ridge17
            ridge17.freeze()


if __name__=='__main__':main()
