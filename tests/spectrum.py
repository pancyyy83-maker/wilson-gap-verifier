"""Check the abstract spectral inequalities against exact rational inertias.

No angular momentum code, special functions, or floating eigensolver.
"""

from fractions import Fraction as F
from random import Random

from bounds import Q, require
from spectral import J, calculate


def inertia(matrix, shift):
    """Number of strictly larger eigenvalues by rational symmetric elimination."""
    b = [
        [F(a) - (shift if i == j else 0) for j, a in enumerate(row)]
        for i, row in enumerate(matrix)
    ]
    count = 0
    while b:
        a = b[0][0]
        require(a != 0, "exact pivot zero")
        count += a > 0
        b = [
            [b[i][j] - b[i][0] * b[0][j] / a for j in range(1, len(b))] for i in range(1, len(b))
        ]
    return count


def trial(seed):
    rng = Random(7921 + seed)
    n = 6
    # A rational orthogonal rotation in the first two coordinates, plus
    # reproducible perturbations to the proposed vectors and eigenvalues.
    v0 = [J * 3 // 5, J * 4 // 5, 0, 0, 0, 0]
    v1 = [-J * 4 // 5, J * 3 // 5, 0, 0, 0, 0]
    W = [v0, v1] + [[J * int(i == k) for i in range(n)] for k in range(2, n)]
    levels = [
        F(17, 10),
        F(133, 100),
        F(132, 100) if seed % 2 else F(55, 100),
        F(31, 100),
        F(19, 100),
        F(1, 10),
    ]
    base = [
        [sum(a * F(v[i] * v[j], J * J) for v, a in zip(W, levels, strict=True)) for j in range(n)]
        for i in range(n)
    ]
    # G is positive by strict diagonal dominance. D is 1 on the retained
    # block and at most delta elsewhere. A_full is defined without truncation.
    tail = 3
    g = [row + [F(rng.randint(-10, 10), 1000) for _ in range(tail)] for row in base]
    g += [
        [g[j][n + i] for j in range(n)] + [F(int(i == j), 2) for j in range(tail)]
        for i in range(tail)
    ]
    scale = [F(1)] * n + [F(1, 10), F(1, 20), F(1, 25)]
    big = [[x * scale[i] * scale[j] for j, x in enumerate(row)] for i, row in enumerate(g)]
    bnd = max(sum(map(abs, row)) for row in g)
    for i, row in enumerate(g):
        require(2 * row[i] > sum(map(abs, row)), "matrix not strictly dominant")
    H = [
        [sum(a * b for a, b in zip(g[i], g[j], strict=True)) for j in range(n)] for i in range(n)
    ]

    # Deliberately coarsen entrywise accuracy for a subset of trials.
    step = 10 ** (24 if seed % 3 else 31)

    def midpoint(f):
        return [[int(x * Q // step) * step for x in row] for row in f]

    rows = [(i, (Q, Q)) for i in range(n)]
    guesses = []
    for v, t in list(zip(W, levels, strict=True))[: 3 + seed % 4]:
        jitter = [z + rng.randint(-(10**9), 10**9) for z in v]
        guesses.append(
            [int(Q * t) + rng.randint(-(10**28), 10**28), [min(J, max(-J, x)) for x in jitter]]
        )
    parts = (midpoint(base), midpoint(H), step, step, int(Q * bnd))
    res = calculate(rows, parts, Q // 100, guesses)
    for level, mat in [("levels", big), ("norm_levels", big), ("finite_levels", base)]:
        for i, (a, b) in enumerate(res[level]):
            require(
                inertia(mat, F(a, Q)) >= i + 1 and inertia(mat, F(b, Q)) <= i,
                "rational inertia rejected an enclosure",
            )
    return res["proof"]
