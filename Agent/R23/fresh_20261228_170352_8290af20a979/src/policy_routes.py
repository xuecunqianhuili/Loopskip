"""R23 action slots, numbered by virtual layer in the official video cache."""
from itertools import combinations

U = tuple(''.join(map(str, c)) for c in combinations(range(1,7), 3))
ROUTES = ('P42',) + tuple(k + u for k in 'SFL' for u in U)
ALL = tuple(range(30))


def plan(name):
    if name == 'F60':
        return ALL, ALL
    if name == 'BS2-42':
        name = 'S123'
    if name not in ROUTES:
        raise ValueError(f'unknown route {name!r}')
    u = () if name == 'P42' else tuple(int(n) + 2 for n in name[1:])
    v = tuple(s for s in range(3, 9) if s not in u)
    return (ALL[:3] + (() if name.startswith('F') else u) + ALL[21:],
            ALL[:3] + (ALL[3:9] if name.startswith('L') else v) + ALL[9:])


def verify():
    from collections import Counter
    p = {name: plan(name) for name in ROUTES}
    assert len(set(p.values())) == len(p) == 61
    assert Counter(sum(map(len, slots)) for slots in p.values()) == {39:20, 42:21, 45:20}
    assert p['P42'] == ((*range(3), *range(21,30)), ALL)
    assert p['S123'] == ((*range(6), *range(21,30)), (*range(3), *range(6,30)))
    for name, (a, b) in p.items():
        assert tuple(sorted(set(a))) == a and tuple(sorted(set(b))) == b
        if name != 'P42':
            chosen = {int(s) for s in name[1:]}
            first = {s-2 for s in a if 3 <= s < 9}
            second = {s-2 for s in b if 3 <= s < 9}
            assert first == (set() if name[0] == 'F' else chosen)
            assert second == (set(range(1,7)) if name[0] == 'L' else set(range(1,7)) - chosen)
    return p


if __name__ == '__main__':
    import json
    print(json.dumps(verify()))
