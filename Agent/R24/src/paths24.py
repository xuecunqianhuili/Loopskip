"""Only the five R24 comparisons. This module has no torch or filesystem dependencies."""

ROUTES = ('S', 'F', 'D')
ALL = ROUTES + ('P', 'B')
_NAMES = dict(P='P42', B='BS2-42', S='Slow45-123', F='Fast39-123', D='Deep48-R1')
_DEPTHS = dict(P=[12, 30], B=[15, 27], S=[15, 30], F=[12, 27], D=[18, 30])
_COUNTS = dict(P=[5]*6, B=[5]*6, S=[6]*3+[5]*3, F=[4]*3+[5]*3, D=[6]*6)
PHYSICAL = [0, 1, 2] + [3, 4, 5, 6, 7, 8]*4 + [9, 10, 11]


def slots(route):
    """Ordered original K/V slots. D combines the whole first and last rounds."""
    stop = {'P': 3, 'F': 3, 'B': 6, 'S': 6, 'D': 9}[route]
    skip = {3, 4, 5} if route in ('B', 'F') else set()
    return [list(range(stop)) + list(range(21, 30)),
            [s for s in range(30) if s not in skip]]


# Independent table. Each pair is (original visual slot, actual physical expert index).
_FIRST_12 = ((0,0),(1,1),(2,2),(21,3),(22,4),(23,5),(24,6),(25,7),(26,8),(27,9),(28,10),(29,11))
_FIRST_15 = ((0,0),(1,1),(2,2),(3,3),(4,4),(5,5),
             (21,3),(22,4),(23,5),(24,6),(25,7),(26,8),(27,9),(28,10),(29,11))
_FIRST_18 = ((0,0),(1,1),(2,2),(3,3),(4,4),(5,5),(6,6),(7,7),(8,8),
             (21,3),(22,4),(23,5),(24,6),(25,7),(26,8),(27,9),(28,10),(29,11))
_SECOND_27 = ((0,0),(1,1),(2,2),(6,6),(7,7),(8,8),(9,3),(10,4),(11,5),(12,6),(13,7),(14,8),
              (15,3),(16,4),(17,5),(18,6),(19,7),(20,8),
              (21,3),(22,4),(23,5),(24,6),(25,7),(26,8),(27,9),(28,10),(29,11))
_SECOND_30 = ((0,0),(1,1),(2,2),(3,3),(4,4),(5,5),(6,6),(7,7),(8,8),
              (9,3),(10,4),(11,5),(12,6),(13,7),(14,8),(15,3),(16,4),(17,5),(18,6),(19,7),(20,8),
              (21,3),(22,4),(23,5),(24,6),(25,7),(26,8),(27,9),(28,10),(29,11))
ORACLE = {'P': (_FIRST_12, _SECOND_30), 'B': (_FIRST_15, _SECOND_27),
          'F': (_FIRST_12, _SECOND_27), 'S': (_FIRST_15, _SECOND_30),
          'D': (_FIRST_18, _SECOND_30)}


def spec(route):
    rows = slots(route)
    reads = [[[i, PHYSICAL[i]] for i in row] for row in rows]
    physical = [[j for _,j in row] for row in reads]
    counts = [sum(row.count(j) for row in physical) for j in range(12)]
    if (reads != [[list(pair) for pair in row] for row in ORACLE[route]]
        or list(map(len, rows)) != _DEPTHS[route]
        or counts != [2]*3 + _COUNTS[route] + [2]*3):
        raise ValueError('R24 path disagreement ' + route)
    return dict(route=route, name=_NAMES[route], slots=rows, reads=reads, physical=physical,
                counts=counts, core_calls=counts[3:9], calls=sum(counts), depths=list(map(len, rows)))


SPECS = {r: spec(r) for r in ALL}
SLOTS = {r: slots(r) for r in ALL}
