"""Second contraction layout for open rectangular patches.

All incident representation indices at a vertex are outgoing. Four-valent
vertices are resolved into two triples joined by an auxiliary identity link.
This implementation never uses the strip-specific two-corner contraction.
"""

from fractions import Fraction as F
from functools import lru_cache
from itertools import product

from bounds import ONE, ZERO, Q, add, coeff, mul, require, signed_root
from gram import _weight
from recouple import corner
from strip import edge_order, fuse


class Patch:
    def __init__(self, width, height=2, flip=False):
        require(
            type(width) is int and width >= 1 and type(height) is int and height >= 1,
            "patch size",
        )
        self.width, self.height, self.flip = width, height, flip
        self.m = width * height
        links = []
        ports = {(x, y): {} for y in range(height + 1) for x in range(width + 1)}
        for x, y in ports:
            for dx, dy, o, i in [(1, 0, "R", "L"), (0, 1, "D", "U")]:
                dst = (x + dx, y + dy)
                if dst in ports:
                    z = len(links)
                    links.append(((x, y), dst))
                    ports[x, y][o] = z
                    ports[dst][i] = z
        self.real = len(links)
        self.ports = ports
        nodes, at = [], {}
        for xy, p in ports.items():
            if len(p) < 4:
                groups = [tuple(p.values())]
            else:
                f = len(links)
                links.append((xy, xy))
                split = ("UL", "DR") if flip else ("UR", "DL")
                groups = [tuple(p[u] for u in z) + (f,) for z in split]
            for group in groups:
                for e in group:
                    if e < self.real:
                        at[xy, e] = len(nodes)
                nodes.append(group)
        self.nodes = tuple(nodes)
        self.edges = len(links)
        self.links = tuple(links)
        self.faces = []
        self.fwd = []
        self.spect = []
        for y in range(height):
            for x in range(width):
                path = ((x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1))
                labels = [ports[p][v] for p, v in zip(path, "RDLU", strict=True)]
                edge, spectator = [], []
                nforward = 0
                for k, xy in enumerate(path):
                    a, b = labels[k - 1], labels[k]
                    v, w = at[xy, a], at[xy, b]
                    if v != w:
                        f = nodes[v][-1]
                        require(f == nodes[w][-1] and f >= self.real, "resolution")
                        edge.append(f)
                        nforward += int(v < w)
                        spectator.append(next(d for d in nodes[v] if d not in (a, f)))
                        a = f
                    edge.append(b)
                    nforward += int(links[b][0] == xy)
                    spectator.append(next((d for d in nodes[w] if d not in (a, b)), -1))
                self.faces.append(tuple(edge))
                self.spect.append(tuple(spectator))
                self.fwd.append(nforward)
        self.faces, self.fwd, self.spect = tuple(self.faces), tuple(self.fwd), tuple(self.spect)
        self.owners = [
            tuple(i for i, f in enumerate(self.faces) if e in f) for e in range(self.edges)
        ]
        require(all(len(z) in (1, 2) for z in self.owners), "incidence")
        self.private = [tuple(e for e in f if len(self.owners[e]) == 1) for f in self.faces]
        self.inside = [i for i, a in enumerate(self.private) if not a]
        self.neighbors = [[] for _ in self.faces]
        for e, owners in enumerate(self.owners):
            if len(owners) == 2:
                i, j = owners
                self.neighbors[i].append((j, e))
                self.neighbors[j].append((i, e))
        self.vacuum = (0,) * self.edges

    def convert_strip(self, state):
        require(len(state) == self.width + 1 and self.height == 1, "strip layout")
        lab = [0] * self.edges
        for x, (a, b, c) in enumerate(state):
            lab[self.ports[x, 0]["D"]] = c
            if x < self.width:
                lab[self.ports[x, 0]["R"]] = a
                lab[self.ports[x, 1]["R"]] = b
        return tuple(lab)

    def modes(self, t, cutoff, max_states=200000):
        require(type(cutoff) is int and 0 < cutoff < Q and t > 0, "mode cutoff")
        cap = edge_order(t, cutoff)
        ks = [(max(0, a), min(b, Q)) for a, b in (coeff(i, t) for i in range(cap))]
        labels = [-1] * self.edges
        results = []
        # Choose a connected sweep, preferring vertices with few unknown links.
        taken = set()
        pending = set(range(len(self.nodes)))
        order = []
        while pending:
            j = min(pending, key=lambda i: (sum(e not in taken for e in self.nodes[i]), i))
            node = self.nodes[j]
            known = [e for e in node if e in taken]
            new = sorted(e for e in node if e not in taken)
            if len(node) == 2:
                known.append(-1)
            order.append((known, new))
            taken.update(new)
            pending.remove(j)

        def visit(j, d):
            if j == len(order):
                results.append((tuple(labels), d))
                require(len(results) <= max_states, "basis budget exceeded")
                return
            known, new = order[j]
            val = [labels[x] if x >= 0 else 0 for x in known]
            if not new:
                if val[2] in fuse(val[0], val[1]):
                    visit(j + 1, d)
                return

            def nxt(k, mass):
                e = new[k]
                bound = cap if e < self.real else 2 * cap - 1
                options = fuse(*val) if len(val) == 2 else range(bound)
                for n in options:
                    if n >= bound:
                        break
                    d1 = mul(mass, ks[n]) if e < self.real else mass
                    if d1[1] < cutoff:
                        continue
                    labels[e] = n
                    val.append(n)
                    if k + 1 < len(new):
                        nxt(k + 1, d1)
                    else:
                        visit(j + 1, d1)
                    val.pop()
                    labels[e] = -1

            nxt(0, d)

        visit(0, ONE)
        require(len(results) == len(set(a for a, d in results)), "duplicate gauge basis")
        results.sort(key=lambda row: (-row[1][1], row[0]))
        return results

    def options(self, x, y):
        choices = [
            tuple(n for n in fuse(x[a[0]], y[a[0]]) if all(n in fuse(x[e], y[e]) for e in a[1:]))
            if a
            else None
            for a in self.private
        ]
        if not self.inside:
            return tuple(choices)
        # Every interior face is a finite dual-graph distance from the exterior.
        # On a common edge e, n_i <= x_e + y_e + n_j. Propagate from the boundary,
        # retaining all choices that pass this two-face necessary condition.
        pending = set(self.inside)
        while pending:
            done = set()
            for i in sorted(pending):
                neigh = [(j, e) for j, e in self.neighbors[i] if choices[j] is not None]
                if not neigh:
                    continue
                if any(not choices[j] for j, _ in neigh):
                    return ((),) * self.m
                upper = min(x[e] + y[e] + max(choices[j]) for j, e in neigh)
                choices[i] = tuple(
                    n
                    for n in range(upper + 1)
                    if all(
                        any(q in fuse(y[e], p) for p in choices[j] for q in fuse(x[e], n))
                        for j, e in neigh
                    )
                )
                done.add(i)
            require(done, "cannot reach boundary in dual graph")
            pending.difference_update(done)
        return tuple(choices)

    def action(self, i, state, n, final=None, future=None):
        """Yield all legal states after multiplying by a face character.

        With a target, prune a shared edge only when it provably cannot
        reach that target. Intermediate spins are otherwise unrestricted.
        """
        if not n:
            if final is None or all(state[e] == final[e] or e in future for e in self.faces[i]):
                yield state, ONE
            return
        f, spec = self.faces[i], self.spect[i]
        options = []
        for e in f:
            poss = fuse(state[e], n)
            if final is not None:
                if e in future:
                    poss = tuple(
                        q for q in poss if any(q in fuse(final[e], p) for p in future[e])
                    )
                else:
                    poss = (final[e],) if final[e] in poss else ()
            if not poss:
                return
            options.append(poss)
        shape = tuple(state[e] for e in f)
        sp = tuple(state[e] if e != -1 else 0 for e in spec)
        for target in product(*options):
            z = face_element(self.fwd[i] % 2, shape, target, sp, n)
            if z != ZERO:
                new = list(state)
                for e, a in zip(f, target, strict=True):
                    new[e] = a
                yield tuple(new), z

    def entry(self, x, y, s, order=None):
        """Projected G_s and G_(2s). No cut on the intermediate rung."""
        if order is None:
            order = tuple(range(self.m))
        allowed = self.options(x, y)
        if not all(allowed):
            return ZERO, ZERO
        steps = {x: (ONE, ONE)}
        for step, i in enumerate(order):
            future = {}
            for e in self.faces[i]:
                for k in self.owners[e]:
                    if k in order[step + 1 :]:
                        future[e] = allowed[k]
            new = {}
            for state, (u, v) in steps.items():
                for n in allowed[i]:
                    a, b = mul(u, _weight(n, s)), mul(v, _weight(n, 2 * s))
                    for z, w in self.action(i, state, n, y, future):
                        p, q = new.get(z, (ZERO, ZERO))
                        new[z] = add(p, mul(a, w)), add(q, mul(b, w))
            steps = new
            if not new:
                break
        require(not steps or list(steps) == [y], "final basis state")
        return steps.get(y, (ZERO, ZERO))


@lru_cache(maxsize=180000)
def face_element(fwd_odd, old, new, spec, n):
    # Cyclic 3j tensors, matrix edge D^j(g) epsilon^j. See METHOD.md.
    if any(
        A not in fuse(a, n) or A not in fuse(s, C)
        for a, A, s, C in zip(old, new, spec, new[-1:] + new[:-1], strict=True)
    ):
        return ZERO
    result = (-1) ** (n * fwd_odd)
    for k, s in enumerate(spec):
        result *= corner(True, s, old[k - 1], old[k], new[k - 1], new[k], n)
        if not result:
            return ZERO
        result *= F(old[k] + 1, new[k] + 1)
    return signed_root(result)
