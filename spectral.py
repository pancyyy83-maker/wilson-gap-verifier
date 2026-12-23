"""Deterministic upper/lower bounds based on integer Ritz witnesses.

No eigenvalue or floating point result from the generator is trusted.
All scaled real quantities in this file are integers with unit 1/Q except
the vectors (unit 1/J) and explicitly marked squared norms.
"""

from math import isqrt

from bounds import Q, decimal_box, gap, require

J = 10**17


def up(x, y):
    require(y > 0, "division by nonpositive integer")
    return -(-x // y)


def sqrt_up(x):
    require(x >= 0, "negative square")
    r = isqrt(x)
    return r + (r * r != x)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def mv(A, z):
    return [dot(a, z) for a in A]


def inputs_ok(guesses, n):
    require(type(guesses) is list and 2 <= len(guesses) <= min(n, 128), "witness count")
    prev = None
    for record in guesses:
        require(type(record) is list and len(record) == 2, "witness format")
        t, v = record
        require(
            type(t) is int and 0 <= t < 10**80 and (prev is None or t <= prev), "witness order"
        )
        require(
            type(v) is list and len(v) == n and all(type(x) is int and abs(x) <= J for x in v),
            "witness vector",
        )
        prev = t


def calculate(rows, mats, cutoff, guesses):
    A, H, ea, eh, B = mats
    inputs_ok(guesses, len(rows))
    av = [mv(A, v) for _, v in guesses]
    hv = [dot(v, mv(H, v)) for _, v in guesses]
    norm2 = sum(dot(v, v) for v in A)
    return from_moments(rows, cutoff, guesses, norm2, av, hv, ea, eh, B)


def from_moments(rows, cutoff, guesses, norm2, av, hv, ea, eh, B):
    """Prove spectral bounds from internally recomputed integer moments."""
    n, r = len(rows), len(guesses)
    inputs_ok(guesses, n)
    theta, vectors = zip(*guesses, strict=True)
    T = up(B * cutoff, Q)
    F = sqrt_up(norm2) + n * ea
    ds = [d[1] for _, d in rows]
    gram = [
        [abs(dot(v, w) - (J * J if j == i else 0)) for j, w in enumerate(vectors)]
        for i, v in enumerate(vectors)
    ]
    # Each group of k leading columns gets its own orthogonality,
    # invariance, cross-block, and finite-complement bounds.
    groups = {}
    losses = []
    resid2 = covered2 = 0  # Units (Q J)^2
    for k, (t, v) in enumerate(guesses, 1):
        l1 = sum(map(abs, v))
        Av = av[k - 1]
        e = ea * l1
        resid2 += sum((abs(y - t * x) + e) ** 2 for y, x in zip(Av, v, strict=True))
        squares = [max(0, abs(y) - e) ** 2 for y in Av]
        covered2 += sum(squares)
        lt = hv[k - 1] + eh * l1 * l1
        lt -= sum(sq // d for sq, d in zip(squares, ds, strict=True))
        require(lt >= 0, "inconsistent spatial second moment")
        losses.append(up(lt, J * J))
        g = up(max(sum(w[:k]) for w in gram[:k]) * Q, J * J)
        require(g < Q // 4, "singular or poorly conditioned witness block")
        R = up(sqrt_up(resid2), J)
        # On span(V), the absolute form error vs V diag(theta) V^T is E.
        E = up(F * g + (Q + g) * R, Q)
        cross = up(Q * R, Q - g)
        tail_frob_sq = F * F - (covered2 * Q) // ((Q + g) * J * J)
        tail_frob = sqrt_up(tail_frob_sq)
        groups[k] = (g, E, cross, tail_frob)

    gr, Er, cr, tr = groups[r]
    lower, coarse, refined, witnesses, finite_up = [], [], [], [], []
    for i in (0, 1):
        # min-max, lower via span of the first i+1 witness vectors
        g0, E0, _, _ = groups[i + 1]
        lo = theta[i] * (Q - g0) // Q - E0
        require(lo > 0, "insufficient lower bound")
        lower.append(lo)
        # Coarse bound: finite eigenvalue + ||M (D-D_S) M||.
        fin = max(up(theta[i] * (Q + gr), Q) + Er, tr) + cr
        finite_up.append(fin)
        base = fin + T
        best = base
        proof = {"method": "norm"}
        for k in range(i + 1, r + 1):
            g, E, h, _ = groups[k]
            a = up(theta[i] * (Q + g), Q) + E
            c = tr if k == r else max(up(theta[k] * (Q + gr), Q) + Er, tr) + cr
            # On the k-vector span perpendicular to the first i vectors,
            # leakage from A to omitted electric states is bounded by w.
            w = sqrt_up(up(cutoff * sum(losses[i:k]) * (Q + g), Q)) + up(g * sqrt_up(T * F), Q)
            if a <= c + T:
                continue
            coupling = sqrt_up(c * T)
            # Schur complement of the bottom-right 2x2 block,
            # bounded at a. Positive denominator follows from a>c+T.
            numerator = h * h * (a - T) + 2 * h * w * coupling + w * w * (a - c)
            limit = a + up(numerator, a * (a - c - T))
            if limit < best:
                best = limit
                proof = dict(method="schur", k=k, a=a, c=c, cross=h, leakage=w)
        require(lo <= best <= base, "invalid eigenvalue ordering")
        coarse.append(base)
        refined.append(best)
        witnesses.append(proof)

    def project(high):
        ratio = (lower[1] * Q // high[0], up(high[1] * Q, lower[0]))
        explicit = 0 < ratio[0] <= ratio[1] < Q
        return dict(ratio=ratio, gap=gap(ratio) if explicit else None)

    return dict(
        levels=list(zip(lower, refined, strict=True)),
        norm_levels=list(zip(lower, coarse, strict=True)),
        finite_levels=list(zip(lower, finite_up, strict=True)),
        error_bound=T,
        B=B,
        norm=project(coarse),
        refined=project(refined),
        finite=project(finite_up),
        proof=witnesses,
        tail_frobenius=tr,
        residual_cross=cr,
        gram_error=gr,
        entry_radii=(ea, eh),
        loss=losses[:2],
    )


def report(result, digits=15):
    def db(t):
        return decimal_box(t, digits) if t else None

    return dict(
        gap=db(result["refined"]["gap"]),
        norm_gap=db(result["norm"]["gap"]),
        finite_gap=db(result["finite"]["gap"]),
        ratio=db(result["refined"]["ratio"]),
        levels=[db(y) for y in result["levels"]],
        method=[str(p.get("k", p["method"])) for p in result["proof"]],
    )
