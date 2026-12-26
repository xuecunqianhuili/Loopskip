from fleet import *
if __name__=='__main__':
    cards=service(scan(),set())
    owners={str(g):GROUPS[int(len(cards)>1 and g==cards[-1])] for g in cards}
    write(D/'runtime/owners.json',owners)
    print(bj(),owners)
    for c in GROUPS:print(c,launch(['src/case14.py',c],LOGS/f'{c}.log').pid)
