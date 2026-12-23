"""Replay an untrusted Wilson-gap certificate using only Python integers.

No NumPy, floating point eigensolver, network access, or installation needed.
For the bundled corpus, run python -I -B verify.py from the extracted folder.
"""

import json
import sys
from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bounds import Q, require
from count import dimension
from gram import matrices
from planar import Patch
from spectral import calculate, inputs_ok, report
from streaming import stream
from strip import enumerate_modes


def obj(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate JSON key")
    return dict(pairs)


def reject_number(x):
    raise ValueError("only integers in certificates")


def read(path):
    require(path.stat().st_size < 20_000_000, "certificate size limit")
    return json.loads(
        path.read_text(encoding="ascii"),
        object_pairs_hook=obj,
        parse_float=reject_number,
        parse_constant=reject_number,
    )


def coupling(x):
    require(type(x) is str and 1 <= len(x) <= 12, "coupling")
    q = Fraction(x)
    require(0 <= q <= 8 and q.denominator <= 1000 and str(q) == x, "noncanonical coupling")
    return q


def verify(data, max_states=4000, dense=False, jobs=1):
    require(type(jobs) is int and 1 <= jobs <= 16, "process count")
    require(
        type(data) is dict
        and set(data) == {"version", "summary", "guesses"}
        and type(data["version"]) is int
        and data["version"] == 1,
        "schema",
    )
    o, guesses = data["summary"], data["guesses"]
    require(type(o) is dict, "invalid summary")
    w, h, e, n, r, flip = (
        o[k] for k in ("width", "height", "cutoff_exponent", "retained", "rank", "flip")
    )
    require(
        all(type(x) is int for x in (w, h, e, n, r)) and type(flip) is bool,
        "dimensions or count types",
    )
    require(
        1 <= w <= 12 and 1 <= h <= 4 and w * h <= 18 and 1 <= e <= 20 and 2 <= n <= max_states,
        "dimensions outside replay budget",
    )
    require(h > 1 or not flip, "no split on strip")
    t, s = coupling(o["temporal"]), coupling(o["spatial"])
    require(t > 0 and r == len(guesses), "temporal coupling or rank")
    inputs_ok(guesses, n)
    d = Q // 10**e
    patch = Patch(w, h, flip) if h > 1 else None
    rows = patch.modes(t, d, n) if patch else enumerate_modes(w, t, d, n)
    require(len(rows) == n == dimension(w, h, t, e), "independent multiplicity count failed")
    if dense:
        mats = matrices(rows, s, patch=patch, jobs=jobs)
        detail = calculate(rows, mats, d, guesses)
    else:
        detail = stream(rows, s, d, guesses, patch, jobs)
    verify_summary = dict(
        width=w,
        height=h,
        flip=flip,
        temporal=str(t),
        spatial=str(s),
        cutoff_exponent=e,
        retained=n,
        rank=r,
        **report(detail),
    )
    require(o == verify_summary, "claimed intervals do not match replay")
    return o, detail


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*")
    parser.add_argument("--quick", action="store_true", help="short bundled run")
    parser.add_argument("--max-states", type=int, default=4000)
    parser.add_argument("--jobs", type=int, default=1, help="local worker count, 1 to 16")
    parser.add_argument("--dense", action="store_true", help="store both reference matrices")
    args = parser.parse_args()
    require(not (args.quick and args.files), "choose either --quick or individual files")
    if args.files:
        files = args.files
    else:
        files = sorted((ROOT / "certificates").glob("*.json"))
        if args.quick:
            files = [
                x
                for x in files
                if x.name in ("one.json", "strip3.json", "square.json", "grid3_low.json")
            ]
    require(len(files) > 0, "no certificates")
    for path in files:
        o, d = verify(read(path), args.max_states, args.dense, args.jobs)
        if o["gap"] is None:
            verdict = "INCONCLUSIVE (no positive gap certified)"
        else:
            verdict = "gap in [" + ", ".join(o["gap"]) + "]"
        print("OK", path.name, "n=" + str(o["retained"]), verdict, flush=True)
    print(
        "Replayed",
        len(files),
        "certificate(s). The underlying mathematics requires separate review.",
    )


if __name__ == "__main__":
    main()
