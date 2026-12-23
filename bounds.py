"""Outward fixed-point intervals. All trusted numeric operations use integers."""

from fractions import Fraction as Rat
from functools import lru_cache
from math import factorial, isqrt

PLACES = 40
Q = 10**PLACES
ZERO = (0, 0)
ONE = (Q, Q)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def bounds(lo, hi=None):
    hi = lo if hi is None else hi
    require(
        type(lo) in (int, Rat) and type(hi) in (int, Rat) and lo <= hi,
        "expected ordered rational endpoints",
    )
    return (lo * Q // 1, -(-hi * Q // 1))


def add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def sub(a, b):
    return (a[0] - b[1], a[1] - b[0])


def mul(a, b):
    if a[0] >= 0 and b[0] >= 0:
        return (a[0] * b[0] // Q, -(-a[1] * b[1] // Q))
    x, y = a
    u, v = b
    vals = (x * u, x * v, y * u, y * v)
    return (min(vals) // Q, -(-max(vals) // Q))


def inv(a):
    require(a[0] > 0, "non-positive denominator")
    return Q * Q // a[1], -(-Q * Q // a[0])


def power(a, n):
    require(type(n) is int and n >= 0, "power")
    y = ONE
    while n:
        if n & 1:
            y = mul(y, a)
        a = mul(a, a)
        n //= 2
    return y


def root(a):
    require(a[0] >= 0, "negative radicand")
    lo, hi = isqrt(Q * a[0]), isqrt(Q * a[1])
    return (lo, hi + (hi * hi != Q * a[1]))


@lru_cache(None)
def signed_root(r):
    """Outward bound for sign(r) sqrt(|r|), with r rational."""
    if r == 0:
        return ZERO
    n, d = abs(r.numerator) * Q * Q, r.denominator
    a = isqrt(n // d)
    b = a + (a * a * d != n)
    return (a, b) if r > 0 else (-b, -a)


@lru_cache(None)
def zseries(n, x):
    """2 I_{n+1}(x) / x, including its limit at x=0."""
    require(type(n) is int and n >= 0 and type(x) in (int, Rat) and x >= 0, "Bessel input")
    r = Rat(x, 2)
    term = r**n / factorial(n + 1)
    s = term
    k = 0
    while True:
        k += 1
        ratio = r * r / (k * (n + k + 1))
        term *= ratio
        if ratio < 1 and term * Q * Q < 1 - ratio:
            return bounds(s, s + term / (1 - ratio))
        s += term


@lru_cache(None)
def coeff(n, x):
    """The normalized temporal multiplier I_(n+1)/I_1."""
    if n == 0:
        return ONE
    return mul(zseries(n, x), inv(zseries(0, x)))


def exp_pos(x):
    require(type(x) in (int, Rat) and x >= 0, "exp input")
    total = term = Rat(1)
    k = 0
    while True:
        k += 1
        ratio = Rat(x, k)
        term *= ratio
        if ratio < 1 and term * Q * Q < 1 - ratio:
            return bounds(total, total + term / (1 - ratio))
        total += term


def _ln_small(x):
    """ln x via 2 atanh((x-1)/(x+1)), 1 <= x <= 2."""
    require(1 <= x <= 2, "log reduction")
    r = (x - 1) / (x + 1)
    t, s, i = r, Rat(0), 1
    while True:
        s += 2 * t / i
        t *= r * r
        i += 2
        tail = 2 * t / (i * (1 - r * r))
        if tail * Q < 1:
            return bounds(s, s + tail)


LN2 = _ln_small(Rat(2))


def ln_pos(x):
    require(x >= 1 and type(x) is Rat, "expected log argument >= 1")
    i = 0
    while x >= 2:
        i += 1
        x /= 2
    a, b = _ln_small(x)
    return a + i * LN2[0], b + i * LN2[1]


def gap(ratio):
    lo, hi = ratio
    require(0 < lo <= hi < Q, "spectral ratio not strictly inside (0,1)")
    return (ln_pos(Rat(Q, hi))[0], ln_pos(Rat(Q, lo))[1])


def decimal_box(ab, digits=15):
    """Round decimal lower bound down and upper bound up, never to nearest."""
    require(0 < digits <= PLACES and ab[0] <= ab[1], "decimal endpoints")
    k = 10 ** (PLACES - digits)

    def fmt(v):
        t, r = divmod(abs(v), 10**digits)
        return ("-" if v < 0 else "") + str(t) + "." + str(r).zfill(digits)

    return [fmt(ab[0] // k), fmt(-(-ab[1] // k))]
