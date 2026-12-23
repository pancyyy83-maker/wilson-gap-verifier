"""Replay without storing either dense matrix.

Accumulate Av_j, v_j^T H v_j and the squared Frobenius norm. Upper
triangles follow by symmetry. No floating-point operations or BLAS.
"""

from gram import lower_triangle, spatial_bound
from spectral import from_moments, inputs_ok


def moments(rows, s, patch, proposals, block=None):
    n = len(rows)
    av = [[0] * n for _ in proposals]
    hv = [0] * len(proposals)
    vectors = [(v, av[k], k) for k, v in enumerate(proposals)]
    ea = eh = norm2 = 0
    for i, j, a, b, ae, he in lower_triangle(rows, s, patch, block=block):
        ea, eh = max(ea, ae), max(eh, he)
        if i == j:
            norm2 += a * a
            for v, y, k in vectors:
                y[i] += a * v[i]
                hv[k] += b * v[i] * v[i]
        else:
            norm2 += 2 * a * a
            two_b = 2 * b
            for v, y, k in vectors:
                y[i] += a * v[j]
                y[j] += a * v[i]
                hv[k] += two_b * v[i] * v[j]
    return norm2, av, hv, ea, eh


def stream(rows, s, cutoff, guesses, patch=None, jobs=1):
    n = len(rows)
    inputs_ok(guesses, n)
    m = patch.m if patch else len(rows[0][0]) - 1
    if jobs == 1:
        norm2, av, hv, ea, eh = moments(rows, s, patch, [v for _, v in guesses])
    else:
        from workers import stream_blocks

        norm2 = ea = eh = 0
        av = [[0] * n for _ in guesses]
        hv = [0] * len(guesses)
        for u, v, w, a, b in stream_blocks(rows, s, patch, jobs, guesses):
            norm2 += u
            ea, eh = max(ea, a), max(eh, b)
            for i, row in enumerate(v):
                hv[i] += w[i]
                av[i] = [x + y for x, y in zip(av[i], row, strict=True)]
    return from_moments(rows, cutoff, guesses, norm2, av, hv, ea, eh, spatial_bound(m, s)[1])
