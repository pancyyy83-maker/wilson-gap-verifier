"""Alternative small-volume oracles.

Construct real CG coefficients by total-spin raising and lowering, not
the factorial sum in recouple.py. Compute the two-plaquette matrix from
two independent Haar integrals of coupled projectors, without face updates.
"""

from fractions import Fraction as F
from functools import lru_cache
from math import comb, factorial

from bounds import ZERO, add, bounds, mul, require, signed_root
from recouple import sadd
from strip import fuse


@lru_cache(None)
def lowered(a, b, c):
    t = (a + b - c) // 2
    high = {0: F(1)}
    for i in range(t):
        high[i + 1] = -high[i] * F((t - i) * (b - t + i + 1), (i + 1) * (a - i))
    norm = sum(map(abs, high.values()))
    row = {(i, t - i): value / norm for i, value in high.items()}
    table = dict(row)
    for k in range(c):
        nxt = {}
        for (i, j), z in row.items():
            for ix, sq in [((i + 1, j), (a - i) * (i + 1)), ((i, j + 1), (b - j) * (j + 1))]:
                if sq:
                    nxt[ix] = sadd(nxt.get(ix, 0), z * F(sq, (k + 1) * (c - k)))
        require(sum(map(abs, nxt.values())) == 1, "lowering normalization")
        table.update(nxt)
        row = nxt
    return table


@lru_cache(None)
def raw_integral(n, x):
    """E[chi_n(U) exp(x Tr(U)/2)] / (n+1) via Haar polynomial moments.

    U_n(t) = sum_j (-1)^j binom(n-j,j) (2t)^(n-2j).
    E[t^(2p)] = Catalan(p)/4^p by the semicircle density.
    The order-90 exponential remainder is bounded by 3^ceil(x) x^91/91!.
    """
    x = F(x)
    degree = 90
    poly = [(n - 2 * j, (-1) ** j * comb(n - j, j) * 2 ** (n - 2 * j)) for j in range(n // 2 + 1)]
    ans = F(0)
    for k in range(n % 2, degree + 1, 2):
        for power, coef in poly:
            p = (k + power) // 2
            ans += F(coef * comb(2 * p, p), (n + 1) * (p + 1) * 4**p) * x**k / factorial(k)
    tail = 3 ** (-(-x // 1)) * x ** (degree + 1) / factorial(degree + 1)
    return ans - tail, ans + tail


@lru_cache(None)
def independent_k(n, s):
    a, b = raw_integral(n, s)
    x, y = raw_integral(0, s)
    require(a >= 0 and x > 0, "insufficient order for reference")
    return bounds(a / y, b / x)


def projector(x, y, s):
    """Bivalent outer edges reduce the two-face graph to a theta graph.

    A normalized function is sqrt(d_a*d_b/d_c) Tr[P_c(D_a(U) tensor D_b(V))].
    Haar-independent U,V carry one central exponential weight each.
    Project onto u in a*A and v in b*B to integrate the two products.
    """
    a, b, c = x[0][0], x[1][0], x[1][2]
    A, B, C = y[0][0], y[1][0], y[1][2]
    norm = signed_root(F((a + 1) * (b + 1) * (A + 1) * (B + 1), (c + 1) * (C + 1)))
    ans = ZERO
    for u in fuse(a, A):
        for v in fuse(b, B):
            pair1, pair2 = lowered(a, A, u), lowered(b, B, v)
            blocks = {}
            for (i, j), f in lowered(a, b, c).items():
                for (i2, j2), g in lowered(A, B, C).items():
                    z = f * g * pair1.get((i, i2), 0) * pair2.get((j, j2), 0)
                    if z:
                        key = (i + j, i2 + j2, i + i2, j + j2)
                        blocks[key] = sadd(blocks.get(key, 0), z)
            x2 = sum(map(abs, blocks.values()))
            w = mul(independent_k(u, s), independent_k(v, s))
            ans = add(ans, mul(w, bounds(x2)))
    return mul(ans, norm)

