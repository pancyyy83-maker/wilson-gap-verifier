"""Exact SU(2) recoupling. A signed square r denotes sign(r)*sqrt(abs(r)).

All local contractions use rationals. The cross-term square-root check in
sadd fails closed if terms do not have the same square-free part.
"""

from fractions import Fraction as F
from functools import lru_cache
from math import factorial as fac
from math import isqrt

from bounds import require
from strip import fuse


def sadd(x, y):
    if not x:
        return y
    if not y:
        return x
    z = abs(x * y)
    d = isqrt(z.numerator * z.denominator)
    require(d * d == z.numerator * z.denominator, "non-rational radical cross term")
    prod = F(2 * d, z.denominator)
    sq = abs(x) + abs(y) + (prod if (x > 0) == (y > 0) else -prod)
    require(sq >= 0, "radical sum")
    return sq if x + y >= 0 else -sq


@lru_cache(None)
def cg(a, i, b, j, c):
    """Signed square of <a/2,a/2-i; b/2,b/2-j | c/2,c/2-k>.

    Magnetic-index offsets i,j start at the highest weight.
    """
    if c not in fuse(a, b) or not 0 <= i <= a or not 0 <= j <= b:
        return 0
    t = (a + b - c) // 2
    k = i + j - t
    if not 0 <= k <= c:
        return 0
    scale = F(
        (c + 1)
        * fac(a - t)
        * fac(b - t)
        * fac(t)
        * fac(c - k)
        * fac(k)
        * fac(i)
        * fac(a - i)
        * fac(j)
        * fac(b - j),
        fac(a + b - t + 1),
    )
    val = sum(
        F(
            (-1) ** z,
            fac(z)
            * fac(t - z)
            * fac(i - z)
            * fac(b - j - z)
            * fac(a - t - i + z)
            * fac(j - t + z),
        )
        for z in range(max(0, i + t - a, t - j), min(t, i, b - j) + 1)
    )
    return scale * val * abs(val)


@lru_cache(None)
def corner(left, s, a, c, A, C, n):
    """Top corner, spectator s, horizontal a -> A, rung c -> C, loop n.

    Left means the left end of the plaquette. The horizontal orientation is
    left to right on both rails. Rungs point down. The spectator is fixed
    at its highest weight and then traced by Schur's lemma.
    """
    if s not in fuse(a, c) or s not in fuse(A, C) or A not in fuse(a, n) or C not in fuse(c, n):
        return 0
    val = 0
    ta, tc = (a + n - A) // 2, (c + n - C) // 2
    for w in range(c + 1):
        if left:
            v = (a + c - s) // 2 - w
            old = cg(a, v, c, w, s)
        else:
            v = w - (s + c - a) // 2
            old = cg(s, 0, c, w, a)
        if not old:
            continue
        for h in range(n + 1):
            u = n - h if left else h
            V, W = v + h - ta, w + u - tc
            if not 0 <= V <= A or not 0 <= W <= C:
                continue
            new = cg(A, V, C, W, s) if left else cg(s, 0, C, W, A)
            term = old * new * cg(a, v, n, h, A) * cg(c, w, n, u, C)
            val = sadd(val, -term if left and h % 2 else term)
    if left:
        return val
    return val * F((s + 1) ** 2, (a + 1) * (A + 1))


@lru_cache(None)
def side(left, spectators, old, new, c, C, n):
    """Product of the top and bottom corners with link normalizations."""
    a, b = old
    A, B = new
    x, y = spectators
    t = corner(left, x, a, c, A, C, n)
    if not t:
        return 0
    # The lower vertex is the reflected upper one. Reversing the
    # magnetic index on the bottom-right corner contributes (-1)^n.
    z = t * corner(not left, y, b, c, B, C, n) * F(c + 1, C + 1)
    if left:
        return z * F((a + 1) * (b + 1), (A + 1) * (B + 1))
    return -z if n % 2 else z


@lru_cache(None)
def column(left_old, left_new, right_old, right_new, c, C, n, k):
    """Contract the shared rung, multiplying characters left to right.

    left_old -> left_new and right_old -> right_new are old/new rail pairs. The intermediate rung x is
    NOT restricted to the retained states. n and k are adjacent face labels.
    """
    out = 0
    for x in fuse(c, n):
        if (
            C not in fuse(x, k)
            or x not in fuse(left_new[0], right_old[0])
            or x not in fuse(left_new[1], right_old[1])
        ):
            continue
        p = side(False, right_old, left_old, left_new, c, x, n)
        if p:
            out = sadd(out, p * side(True, left_new, right_old, right_new, x, C, k))
    return out


@lru_cache(None)
def allowed(rail, other):
    a, b = rail
    A, B = other
    return tuple(n for n in fuse(a, A) if n in fuse(b, B))


EMPTY = (0, 0)


def character_product(old, new, faces):
    """Exact signed square of <new | product_i chi_(faces[i]) | old>."""
    require(len(old) == len(new) == len(faces) + 1, "chain dimensions")
    left_old = left_new = EMPTY
    n, z = 0, 1
    for (a, b, c), (A, B, C), k in zip(old, new, tuple(faces) + (0,), strict=True):
        right_old, right_new = (a, b), (A, B)
        z *= column(left_old, left_new, right_old, right_new, c, C, n, k)
        if not z:
            return 0
        left_old, left_new, n = right_old, right_new, k
    return z
