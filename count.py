"""Independent dimension count by vertex sweep, no virtual links.

Every four-valent vertex with incoming legs (a,b) and outgoing legs (c,d)
has dim Inv(V_a x V_b x V_c x V_d) = |fuse(a,b) intersect fuse(c,d)|.
A histogram of nonzero physical links determines the temporal multiplier.
"""

import sys
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bounds import ONE, Q, coeff, mul, require
from strip import edge_order


def multiplicity(a, b, c, d):
    if (a + b + c + d) % 2:
        return 0
    return max(0, (min(a + b, c + d) - max(abs(a - b), abs(c - d))) // 2 + 1)


def dimension(w, h, t, e, details=False):
    require(w >= 1 and h >= 1 and t > 0 and type(e) is int and 1 <= e <= 25, "size or exponent")
    if w < h:
        w, h = h, w
    cut = Q // 10**e
    cap = edge_order(t, cut)
    ks = [coeff(i, t) for i in range(cap)]

    @lru_cache(None)
    def weight(labels):
        if not labels:
            return ONE
        return mul(weight(labels[:-1]), ks[labels[-1]])

    @lru_cache(None)
    def choices(a, b, last_x, last_y):
        # Sorted by an upper bound on the added temporal weight.
        z = []
        for c in range(1 if last_x else cap):
            for d in range(1 if last_y else cap):
                k = multiplicity(a, b, c, d)
                if k:
                    u = mul(ks[c], ks[d])[1]
                    if u >= cut:
                        z.append((u, c, d, tuple(x for x in (c, d) if x), k))
        return sorted(z, reverse=True)

    rows = {((0,) * (h + 1), 0, ()): 1}
    peak = 0
    for x in range(w + 1):
        for y in range(h + 1):
            new = defaultdict(int)
            for (front, b, labels), num in rows.items():
                a = front[y]
                scale = weight(labels)[1]
                for upper, c, d, pair, k in choices(a, b, x == w, y == h):
                    if scale * upper < cut * Q:
                        break
                    key = tuple(sorted(labels + pair))
                    if weight(key)[1] >= cut:
                        new[(front[:y] + (c,) + front[y + 1 :], d, key)] += k * num
            rows = new
            peak = max(peak, len(rows))
    total = 0
    for (front, b, labels), v in rows.items():
        require(not any(front) and not b, "unclosed boundary")
        require(weight(labels)[0] >= cut, "threshold ambiguity: raise precision")
        total += v
    if details:
        return total, peak, len(rows)
    return total


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("width", type=int)
    p.add_argument("height", type=int)
    p.add_argument("beta", type=Fraction)
    p.add_argument("exponent", type=int)
    a = p.parse_args()
    n, peak, classes = dimension(a.width, a.height, a.beta, a.exponent, True)
    print("Retained physical modes:", n)
    print("Distinct spin histograms:", classes, " Peak sweep records:", peak)
    print("GiB for one dense binary64 matrix:", format(8 * n * n / 2**30, ".5g"))
