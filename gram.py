"""Exact finite support of the spatial character integrals, with interval weights."""

from functools import lru_cache

from bounds import (
    ONE,
    ZERO,
    Q,
    add,
    coeff,
    exp_pos,
    inv,
    mul,
    power,
    require,
    root,
    signed_root,
    zseries,
)
from recouple import EMPTY, allowed, column


def spatial_bound(m, s):
    return power(mul(exp_pos(s), inv(zseries(0, s))), m)


def spatial_second_scale(m, s):
    return power(mul(zseries(0, 2 * s), inv(power(zseries(0, s), 2))), m)


@lru_cache(None)
def _factors(left_old, left_new, right_old, right_new, c, C):
    return tuple(
        (n, k, signed_root(val))
        for n in allowed(left_old, left_new)
        for k in allowed(right_old, right_new)
        if (val := column(left_old, left_new, right_old, right_new, c, C, n, k))
    )


@lru_cache(None)
def _weight(k, s):
    a, b = coeff(k, s)
    return a * (k + 1), b * (k + 1)


@lru_cache(maxsize=65536)
def _kernel(left_old, left_new, right_old, right_new, c, C, s):
    return tuple(
        (n, k, mul(v, _weight(k, s)), mul(v, _weight(k, 2 * s)))
        for n, k, v in _factors(left_old, left_new, right_old, right_new, c, C)
    )


def entry(old, new, s):
    """Compute <old|G_s|new> and <old|G_2s|new> together.

    G_s = product of exp(s * normalized trace)/Z(s) over plaquettes.
    G_s^2 = spatial_second_scale * G_2s. No angular quadrature.
    """
    left_old = left_new = EMPTY
    p = {0: ONE}
    q = {0: ONE}
    for (a, b, c), (A, B, C) in zip(old, new, strict=True):
        right_old, right_new = (a, b), (A, B)
        u, v = {}, {}
        for n, k, x, y in _kernel(left_old, left_new, right_old, right_new, c, C, s):
            if n in p:
                u[k] = add(u.get(k, ZERO), mul(p[n], x))
                v[k] = add(v.get(k, ZERO), mul(q[n], y))
        if not u:
            return ZERO, ZERO
        p, q, left_old, left_new = u, v, right_old, right_new
    return p.get(0, ZERO), q.get(0, ZERO)


def lower_triangle(rows, s, patch=None, progress=None, block=None):
    """Generate midpoint and error for each nontrivial lower-triangle pair."""
    size = len(rows)
    m = len(rows[0][0]) - 1 if patch is None else patch.m
    compute = entry if patch is None else patch.entry
    S = spatial_second_scale(m, s)
    sqrt_d = [root(d) for _, d in rows]
    for i in range(size) if block is None else range(*block):
        x = rows[i][0]
        if progress is not None:
            progress(i, size)
        for j in range(i + 1):
            y = rows[j][0]
            g, h = compute(x, y, s)
            if g == h == ZERO:
                require(i != j, "zero diagonal")
                continue
            d = mul(sqrt_d[i], sqrt_d[j])
            a0, a1 = mul(g, d)
            h0, h1 = mul(mul(h, S), d)
            av = (a0 + a1) // 2
            hv = (h0 + h1) // 2
            if i == 0:
                require(a0 <= Q <= a1 and h0 <= S[1] and S[0] <= h1, "vacuum test")
            yield i, j, av, hv, a1 - av, h1 - hv


def matrices(rows, s, progress=None, patch=None, jobs=1):
    """Return integer midpoints of A = sqrt(D) G sqrt(D) and
    H = sqrt(D) G^2 sqrt(D), with uniform entrywise radii.
    """
    size = len(rows)
    m = len(rows[0][0]) - 1 if patch is None else patch.m
    A, H = [[0] * size for _ in rows], [[0] * size for _ in rows]
    ea = eh = 0
    if jobs > 1:
        from workers import triangle_blocks

        it = triangle_blocks(rows, s, patch, jobs)
    else:
        it = lower_triangle(rows, s, patch, progress)
    for i, j, av, hv, ae, he in it:
        ea, eh = max(ea, ae), max(eh, he)
        A[i][j] = A[j][i] = av
        H[i][j] = H[j][i] = hv
    return A, H, ea, eh, spatial_bound(m, s)[1]
