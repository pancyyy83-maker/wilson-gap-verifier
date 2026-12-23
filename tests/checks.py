"""Small reproducible independent-oracle checks. Run with python -I -B tests/checks.py."""

import copy
import random
import sys
import unittest
from fractions import Fraction as Rat
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from reference import independent_k, lowered, projector, raw_integral
from spectrum import trial

from bounds import (
    ONE,
    ZERO,
    Q,
    add,
    bounds,
    coeff,
    decimal_box,
    gap,
    ln_pos,
    mul,
    power,
    require,
    zseries,
)
from count import dimension
from gram import entry
from planar import Patch
from recouple import cg
from strip import enumerate_modes, fuse
from verify import read, verify


def overlaps(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


def sign_apply(box, sign):
    return box if sign > 0 else (-box[1], -box[0])


def sign(box):
    require(box[0] > 0 or box[1] < 0, "ambiguous phase")
    return 1 if box[0] > 0 else -1


def apply(patch, vec, face, n):
    ret = {}
    for v, w in vec.items():
        for u, k in patch.action(face, v, n):
            ret[u] = add(ret.get(u, ZERO), mul(k, w))
    return ret


def equal_vectors(u, v):
    return all(overlaps(u.get(k, ZERO), v.get(k, ZERO)) for k in u.keys() | v.keys())


class Checks(unittest.TestCase):
    def test_01_cg_independent_ladder(self):
        for a, b in product(range(8), repeat=2):
            for c in fuse(a, b):
                z = lowered(a, b, c)
                for i, j in product(range(a + 1), range(b + 1)):
                    self.assertEqual(z.get((i, j), 0), cg(a, i, b, j, c))

    def test_02_haar_moments(self):
        for s in (Rat(1, 2), 1, 2, 4, 8):
            for n in range(9):
                self.assertTrue(overlaps(zseries(n, s), bounds(*raw_integral(n, s))))
                self.assertTrue(overlaps(coeff(n, s), independent_k(n, s)))

    def test_03_one_plaquette_fusion(self):
        def state(x):
            return ((x, x, x), (0, 0, x))

        for i, j in product(range(6), repeat=2):
            g, h = entry(state(i), state(j), 2)
            for actual, s in [(g, 2), (h, 4)]:
                theory = ZERO
                for k in fuse(i, j):
                    theory = add(theory, mul(bounds(k + 1), independent_k(k, s)))
                self.assertTrue(overlaps(sign_apply(actual, (-1) ** (i + j)), theory))

    def test_04_two_plaquette_projectors(self):
        states = [x for x, d in enumerate_modes(2, 2, Q // 10**6)]
        self.assertEqual(len(states), 14)
        phases = [sign(entry(states[0], x, 2)[0]) for x in states]
        for i, x in enumerate(states):
            for j, y in enumerate(states[: i + 1]):
                for g, s in zip(entry(x, y, 2), (2, 4), strict=True):
                    expected = projector(x, y, s)
                    self.assertTrue(
                        overlaps(sign_apply(g, phases[i] * phases[j]), expected),
                        (i, j, g, expected),
                    )

    def test_05_strip_and_planar(self):
        # Includes inequivalent top and bottom labels and both matrix directions.
        for m in (1, 2, 3, 4):
            p = Patch(m, 1)
            rows = enumerate_modes(m, 2, Q // 10**5)
            converted = [p.convert_strip(x) for x, d in rows]
            self.assertEqual(set(converted), set(x for x, d in p.modes(2, Q // 10**5)))
            phase = {0: 1}
            adj = {}
            for i, (x, _) in enumerate(rows):
                for j, (y, _) in enumerate(rows):
                    direct = entry(x, y, 2)
                    second = p.entry(converted[i], converted[j], 2, tuple(reversed(range(m))))
                    good = [
                        s
                        for s in (1, -1)
                        if all(
                            overlaps(sign_apply(a, s), b)
                            for a, b in zip(direct, second, strict=True)
                        )
                    ]
                    self.assertTrue(good, (m, i, j))
                    if len(good) == 1:
                        adj.setdefault(i, []).append((j, good[0]))
            # One consistent sign per basis vector, not a free sign per entry.
            for i in range(len(rows)):
                if i in phase and i:
                    continue
                phase[i] = 1
                stack = [i]
                while stack:
                    k = stack.pop()
                    for j, s in adj.get(k, []):
                        v = s * phase[k]
                        if j not in phase:
                            phase[j] = v
                            stack.append(j)
                        self.assertEqual(v, phase[j])

    def test_06_modes_independent_count(self):
        for w, h, t, e in [
            (1, 1, 2, 10),
            (2, 2, 2, 8),
            (3, 2, 2, 6),
            (3, 3, 1, 8),
            (3, 3, 2, 5),
            (4, 1, 4, 6),
        ]:
            size = dimension(w, h, t, e)
            for flip in (False, True):
                self.assertEqual(len(Patch(w, h, flip).modes(t, Q // 10**e)), size)
        self.assertEqual(dimension(3, 3, 2, 8), 40983)
        self.assertEqual(dimension(4, 4, 2, 8), 828173)

    def test_07_fusion_and_commuting_loops(self):
        rng = random.Random(622014)
        for w, h in ((2, 2), (3, 2), (3, 3)):
            p = Patch(w, h)
            states = p.modes(2, Q // 10**4)
            for _ in range(12):
                v = {rng.choice(states)[0]: ONE}
                i, j = rng.sample(range(p.m), 2)
                a = apply(p, apply(p, v, i, 1), i, 1)
                b = apply(p, v, i, 2)
                for u, d in v.items():
                    b[u] = add(b.get(u, ZERO), d)
                self.assertTrue(equal_vectors(a, b))
                a = apply(p, apply(p, v, i, 1), j, 1)
                b = apply(p, apply(p, v, j, 1), i, 1)
                self.assertTrue(equal_vectors(a, b))

    def test_08_interior_haar_and_order(self):
        p = Patch(3, 3)
        v = {p.vacuum: ONE}
        text = []
        for i in range(9):
            t = apply(p, v, i, 1)
            self.assertEqual(len(t), 1)
            u, a = next(iter(t.items()))
            text.append((u, sign(a)))
            self.assertTrue(overlaps(sign_apply(a, sign(a)), ONE))
            ans = p.entry(p.vacuum, u, 2)[0]
            self.assertTrue(
                overlaps(sign_apply(ans, sign(a)), mul(bounds(2), independent_k(1, 2)))
            )
        for i, (x, a) in enumerate(text):
            for j, (y, b) in enumerate(text):
                g = p.entry(x, y, 2, tuple(reversed(range(9))))[0]
                theory = (
                    add(ONE, mul(bounds(3), independent_k(2, 2)))
                    if i == j
                    else mul(bounds(4), power(independent_k(1, 2), 2))
                )
                self.assertTrue(overlaps(sign_apply(g, a * b), theory))
        rng = random.Random(20261223)
        rows = p.modes(2, Q // 10**4)
        for _ in range(36):
            x, y = [v for v, d in rng.sample(rows, 2)]
            a = p.entry(x, y, 2)
            b = p.entry(y, x, 2, rng.sample(range(9), 9))
            self.assertTrue(all(overlaps(z, t) for z, t in zip(a, b, strict=True)))

    def test_09_analytic_spatial_zero(self):
        data = read(ROOT / "certificates/spatial_zero.json")
        o, d = verify(data)
        truth = gap(power(independent_k(1, 2), 4))
        self.assertTrue(overlaps(d["refined"]["gap"], truth))
        self.assertEqual(o["spatial"], "0")

    def test_10_mutated_witness(self):
        src = read(ROOT / "certificates/one.json")
        verify(src)
        for edit in ("gap", "modes", "zero", "duplicate", "integer", "coupling", "missing"):
            data = copy.deepcopy(src)
            if edit == "gap":
                data["summary"]["gap"][0] = "0.000000000000000"
            if edit == "modes":
                data["summary"]["retained"] += 1
            if edit == "zero":
                data["guesses"][0][1] = [0] * data["summary"]["retained"]
            if edit == "duplicate":
                data["guesses"][1] = data["guesses"][0]
            if edit == "integer":
                data["guesses"][0][1][0] = 0.125
            if edit == "coupling":
                data["summary"]["spatial"] = "3"
            if edit == "missing":
                data["guesses"].pop()
            with self.assertRaises(ValueError):
                verify(data)

    def test_11_rounding_extremes(self):
        self.assertEqual(decimal_box((-1, 1), 3), ["-0.001", "0.001"])
        self.assertEqual(ln_pos(Rat(1)), ZERO)
        for a, b in product(range(-7, 8), range(-7, 8)):
            self.assertTrue(
                overlaps(mul(bounds(Rat(a, 3)), bounds(Rat(b, 7))), bounds(Rat(a * b, 21)))
            )
        with self.assertRaises(ValueError):
            gap((0, 1))
        with self.assertRaises(ValueError):
            gap((1, Q))

    def test_12_rational_spectral_inertia(self):
        results = [trial(k) for k in range(30)]
        self.assertTrue(all(x[0]["method"] == "schur" for x in results))
        self.assertTrue(any(x[1].get("k", 0) > 2 for x in results))

    def test_13_same_integer_reductions(self):
        for name in ["one", "two", "strip3", "grid3_low"]:
            z = read(ROOT / ("certificates/" + name + ".json"))
            self.assertEqual(verify(z, dense=True), verify(z, dense=False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
