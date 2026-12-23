"""Gauge-invariant spin-network labels for a row of open square plaquettes.

State = tuple of columns (top edge to right, bottom edge to right, rung).
Boundary horizontals are virtual spin zero. Spins are stored as 2j.
"""

from fractions import Fraction as Rat
from functools import lru_cache
from math import factorial

from bounds import ONE, Q, coeff, mul, require


@lru_cache(None)
def fuse(a, b):
    return range(abs(a - b), a + b + 1, 2)


def valid(state):
    a = b = 0
    for x, y, c in state:
        if min(x, y, c) < 0 or x not in fuse(a, c) or y not in fuse(b, c):
            return False
        a, b = x, y
    return len(state) >= 2 and a == b == 0


def edge_order(t, cutoff):
    """All individual 2j >= cap have d <= cutoff, by a series bound.

    I_(n+1)(t)/I_1(t) <= (t/2)^n/(n+1)! by a termwise comparison.
    The majorant is nonincreasing from cap onwards. Every other link
    multiplier belongs to [0,1] by normalized convolution.
    """
    n = 1
    while n + 2 < Rat(t, 2) or Rat(t, 2) ** n * Q > cutoff * factorial(n + 1):
        n += 1
    return n


def enumerate_modes(m, t, cutoff, max_states=200000):
    """Retain d >= cutoff/Q (also keep ties by the upper bound).

    Return a list (state, interval d). Branches have a proven upper
    bound because extending a label multiplies by numbers in [0,1].
    """
    require(
        type(m) is int
        and m >= 1
        and type(t) in (int, Rat)
        and t > 0
        and type(cutoff) is int
        and 0 < cutoff < Q,
        "label enumeration input",
    )
    cap = edge_order(t, cutoff)
    ks = [coeff(i, t) for i in range(cap)]
    ks = [(max(0, u), min(Q, v)) for u, v in ks]
    rungs = [i for i, k in enumerate(ks) if k[1] >= cutoff]
    stack = []
    out = []

    def visit(a, b, d, pos):
        if pos == m:
            if a == b:
                z = mul(d, ks[a])
                if z[1] >= cutoff:
                    out.append((tuple(stack) + ((0, 0, a),), z))
                    require(len(out) <= max_states, "basis budget exceeded")
            return
        for c in rungs:
            u = mul(d, ks[c])
            if u[1] < cutoff:
                continue
            # No ordering assumption on the Bessel coefficients is needed.
            for x in fuse(a, c):
                if x >= cap:
                    break
                v = mul(u, ks[x])
                if v[1] < cutoff:
                    continue
                yy = (
                    (x,)
                    if pos == m - 1 and x in fuse(b, c)
                    else (() if pos == m - 1 else fuse(b, c))
                )
                for y in yy:
                    if y >= cap:
                        break
                    z = mul(v, ks[y])
                    if z[1] >= cutoff:
                        stack.append((x, y, c))
                        visit(x, y, z, pos + 1)
                        stack.pop()

    visit(0, 0, ONE, 0)
    out.sort(key=lambda row: (-row[1][1], row[0]))
    return out
