"""Standalone check (no artifact imports): for the curated toggle DFA
(state 0 safe, 1 unsafe, 2 bad; predicate 0 = toggle, predicate 1 = action),
compute the per-predicate direction conditions H_p and C_p over the Boolean
lattice 2^P for both within-event orders, using the right-language preorder.
Question: can the action predicate move alone (toggle threshold frozen)?"""
from itertools import combinations

def step(q, a):            # categorical step, a in {0: toggle, 1: action, 2: OTHER}
    if q == 2: return 2
    if q == 0: return 1 if a == 0 else 0
    if a == 0: return 0
    if a == 1: return 2
    return 1

def lifted(order):
    def delta(q, v):
        if not v: return step(q, 2)
        for a in order:
            if a in v: q = step(q, a)
        return q
    return delta

K, NQ, BAD = 2, 3, 2
VALS = [frozenset(c) for r in range(K + 1) for c in combinations(range(K), r)]

def preorder(delta):
    R = {(q, p): not (q == BAD and p != BAD) for q in range(NQ) for p in range(NQ)}
    changed = True
    while changed:
        changed = False
        for (q, p), ok in list(R.items()):
            if ok and any(not R[(delta(q, v), delta(p, v))] for v in VALS):
                R[(q, p)] = False; changed = True
    return R

def reachable(delta):
    seen, frontier = set(), [0]
    while frontier:
        q = frontier.pop()
        if q in seen: continue
        seen.add(q); frontier += [delta(q, v) for v in VALS]
    return seen

for order in [(0, 1), (1, 0)]:
    delta, R = lifted(order), None
    R = preorder(delta); reach = reachable(delta)
    print(f"within-event order {order}: reachable={sorted(reach)}")
    for p in range(K):
        ctx = [v for v in VALS if p not in v]
        H = all(R[(delta(q, v), delta(q, v | {p}))] for q in reach for v in ctx)
        C = all(R[(delta(q, v | {p}), delta(q, v))] for q in reach for v in ctx)
        print(f"  predicate {p} ({'toggle' if p==0 else 'action'}): H={H} C={C} -> S_p={[r for r,ok in (('hazard',H),('clearing',C)) if ok]}")
