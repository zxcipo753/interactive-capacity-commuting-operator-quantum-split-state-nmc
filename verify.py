#!/usr/bin/env python3
"""Finite checks for interactive quantum split-state non-malleable coding.

The examples exercise individual identities and dimension inequalities.
They do not establish the asymptotic security bounds. The v=3 mask and
the two-bit erasure index are small algebraic examples outside the
asymptotic design rules. The rate tests use synthetic overheads for
width inequalities. The row test separately checks the tag arithmetic
for given list parameters. The auxiliary curve in rate_test is numerical
only. No coding theorem is claimed for it.

The uniform constructions use pairs of rational numbers for complex entries.
The suffix and carrier tests combine exact width arithmetic with fixed-seed
complex floating-point examples. No files, network or packages are needed.
Run with Python 3.8 or later using
python3 -I -B -W error verify.py
"""

# MIT License
#
# Copyright (c) 2026 Qian Peng and Peiwei Wu
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import cmath
import math
import random
from math import sqrt
from collections import Counter
from fractions import Fraction as Q
from itertools import product


def check(condition, label):
    if not condition:
        raise AssertionError(label)


class C:
    """An element of Q(i)."""
    __slots__ = ("r", "i")

    def __init__(self, r=0, i=0):
        self.r, self.i = Q(r), Q(i)

    def __eq__(self, other):
        z = coerce(other)
        return self.r == z.r and self.i == z.i

    def __add__(self, other):
        z = coerce(other)
        return C(self.r + z.r, self.i + z.i)

    __radd__ = __add__

    def __neg__(self):
        return C(-self.r, -self.i)

    def __sub__(self, other):
        return self + (-coerce(other))

    def __rsub__(self, other):
        return coerce(other) + (-self)

    def __mul__(self, other):
        z = coerce(other)
        return C(self.r * z.r - self.i * z.i, self.r * z.i + self.i * z.r)

    __rmul__ = __mul__

    def conj(self):
        return C(self.r, -self.i)

    def __repr__(self):
        return "({}+{}i)".format(self.r, self.i)


def coerce(x):
    return x if isinstance(x, C) else C(x)


def array(n, m, entry):
    return tuple(tuple(coerce(entry(a, b)) for b in range(m)) for a in range(n))


def mat(rows):
    return array(len(rows), len(rows[0]), lambda i, j: rows[i][j])


def eye(n):
    return array(n, n, lambda i, j: int(i == j))


def adj(a):
    return array(len(a[0]), len(a), lambda i, j: a[j][i].conj())


def mul(a, b):
    check(len(a[0]) == len(b), "matrix shapes")
    return array(len(a), len(b[0]), lambda i, j:
                 sum(x * b[k][j] for k, x in enumerate(a[i]) if x != 0))


def add(*args):
    return array(len(args[0]), len(args[0][0]),
                 lambda i, j: sum(a[i][j] for a in args))


def scale(s, a):
    return array(len(a), len(a[0]), lambda i, j: a[i][j] * s)


def kron(a, b):
    h, w = len(b), len(b[0])
    return array(len(a)*h, len(a[0])*w, lambda i, j:
                 a[i//h][j//w] * b[i % h][j % w])


def tr(a):
    return sum(a[i][i] for i in range(len(a)))


def trace_last(a, d):
    n = len(a)//d
    return array(n, n, lambda i, j: sum(a[i*d+l][j*d+l] for l in range(d)))


def positive(a):
    """Exact Hermitian Schur complements, including zero pivots."""
    if adj(a) != a:
        return False
    while a:
        p = a[0][0].r
        if p < 0 or (not p and any(x != 0 for x in a[0])):
            return False
        a = array(len(a)-1, len(a)-1, lambda i, j:
                  a[i+1][j+1] - (a[i+1][0]*a[0][j+1]*Q(1, p) if p else 0))
    return True


def sandwich(a, b):
    return mul(mul(a, b), adj(a))


I = eye(2)
ii = C(0, 1)
X = mat([[0, 1], [1, 0]])
Y = mat([[0, -ii], [ii, 0]])
Z = mat([[1, 0], [0, -1]])
paulis = (I, X, Z, Y)


def coeff_test():
    # Side marginal is nontracial and does not commute with all coefficients.
    weights = (Q(3, 5), Q(2, 5))
    r = mat([[weights[0], 0], [0, weights[1]]])
    ds = [r, scale(Q(1, 11), X), scale(Q(1, 13), Y), scale(Q(1, 17), Z)]
    rho = scale(Q(1, 2), add(*(kron(p, a) for p, a in zip(paulis, ds))))
    check(positive(rho) and positive(add(kron(I, r), scale(-1, rho))), "cover")
    check(mul(r, ds[1]) != mul(ds[1], r), "noncommuting fixture")
    qs = []
    for p, d in zip(paulis, ds):
        obs = mul(kron(p, I), rho)
        block = array(2, 2, lambda i, j: obs[i][j]+obs[i+2][j+2])
        check(block == d, "partial coefficient")
        h = array(2, 2, lambda i, j: d[i][j]*(2/(weights[i]+weights[j])))
        check(add(mul(r, h), mul(h, r)) == scale(2, d), "dual representative")
        q = tr(mul(d, h))
        check(q == tr(mul(r, mul(h, h))) and q.i == 0, "dual square")
        qs.append(q.r)
    walsh = [[1 if mul(p, a) == mul(a, p) else -1 for a in paulis]
             for p in paulis]
    coeffs = [sum(v*q for v, q in zip(row, qs)) for row in walsh]
    check(qs[0] == 1 and min(coeffs) >= 0 and sum(qs) <= 2, "positive spectrum")
    probs = [Q(n, 10) for n in (1, 2, 3, 4)]
    bias = max(abs(sum(p*v for p, v in zip(probs, row))) for row in walsh[1:])
    check(sum(p*q for p, q in zip(probs, qs)) <= Q(2, 4)+bias, "biased mean")

    # Coherent history, changed word basis and redundant copy.
    hist = [I, X, Z, mul(Z, X)]
    basis = [array(2, 2, lambda x, y: int((x, y) == (i, j)))
             for i, j in product(range(2), repeat=2)]
    change = array(4, 4, lambda a, j: tr(mul(adj(hist[j]), basis[a])))
    check(mul(change, adj(change)) == scale(2, eye(4)), "scaled basis matrix")
    def reduced(ops, norm):
        return array(8, 8, lambda x, y: norm*sum(
            mul(kron(mul(adj(ops[y//2]), ops[x//2]), I), rho)[2*t+x%2][2*t+y%2]
            for t in range(2)))
    state = reduced(hist, Q(1, 4))
    units = reduced(basis, Q(1, 2))
    check(scale(Q(1, 2), sandwich(kron(change, I), state)) == units,
          "history basis change")
    check(units == scale(Q(1, 2), kron(I, rho)), "redundant trace factor")


def normalized_choi(ks):
    n, m = len(ks[0][0]), len(ks[0])
    return array(n*m, n*m, lambda a, b: Q(1, n)*sum(
        k[a % m][a//m]*k[b % m][b//m].conj() for k in ks))


def compression_test():
    h = mat([[1, 1], [1, -1]])
    phase = mat([[1, 0], [0, ii]])
    cnot = array(4, 4, lambda i, j: int(i == (j ^ (j >> 1))))
    u = mul(kron(phase, I), mul(cnot, scale(Q(1, 2), kron(h, h))))
    check(mul(u, adj(u)) == eye(4), "encoding unitary")
    # Measure one bit in an asymmetric basis and keep a qubit plus that bit.
    rot = mat([[Q(3, 5), -Q(4, 5)], [Q(4, 5), Q(3, 5)]])
    v = mul(kron(rot, phase), cnot)
    ks = [array(4, 4, lambda i, j: v[i][j] if i//2 == c else 0) for c in range(2)]
    check(add(*(mul(adj(k), k) for k in ks)) == eye(4), "compression TP")
    j = normalized_choi(ks)
    check(trace_last(j, 4) == scale(Q(1, 4), eye(4)), "copy marginal")
    check(positive(add(scale(Q(1, 2), eye(16)), scale(-1, j))), "classical cover")
    ut = mat(list(zip(*u)))
    pulled = sandwich(kron(ut, eye(4)), j)
    extracted = array(8, 8, lambda a, b: sum(
        pulled[8*(a//4)+4*t+a%4][8*(b//4)+4*t+b%4] for t in range(2)))
    ks_raw = [array(4, 2, lambda i, j: m[i][2*j+t])
              for m in [mul(k, u) for k in ks] for t in range(2)]
    check(extracted == scale(Q(1, 2), normalized_choi(ks_raw)), "Bell transpose")
    wrong = sandwich(kron(adj(u), eye(4)), j)
    check(wrong != pulled, "transpose and adjoint differ")
    f = mat([[1, Q(1, 2)], [0, ii]])
    check(positive(add(scale(2, I), scale(-1, mul(adj(f), f)))), "reference cap")
    filt = sandwich(kron(f, eye(4)), extracted)
    check(trace_last(filt, 4) == scale(Q(1, 2), mul(f, adj(f))), "filtered copy")


def tree_test():
    # The public bit determines the dominant sender. For one branch the
    # next sender changes again using the second bit. Both local instruments
    # are controlled by the physical input qubit.
    one = mat([[1, 0], [0, 0]])
    rot = mat([[Q(3, 5), -Q(4, 5)], [Q(4, 5), Q(3, 5)]])
    prior = mat([[Q(3, 5)], [0], [0], [Q(4, 5)]])
    def expectation(op):
        return mul(adj(prior), mul(op, prior))[0][0]
    def eff(m):
        return mul(adj(m), m)
    def next_local(ms, h, bit):
        ans = []
        for x in range(2):
            angle = (x + len(h) + sum(h)) % 3
            u = [I, rot, mul(phase, rot)][angle]
            a = sandwich(u, one)
            if bit:
                a = add(I, scale(-1, a))
            ans.append(mul(a, ms[x]))
        return ans
    phase = mat([[1, 0], [0, ii]])
    def avg(ms):
        return scale(Q(1, 2), add(*(eff(m) for m in ms)))
    nodes = [((), 0, 0, [I, I], [I, I])]
    for depth in range(5):
        check(add(*(scale(Q(1, pow(2, b)), avg(aops)) for _, a, b, aops, bops in nodes))
              == I, "Alice fair receipts")
        check(add(*(scale(Q(1, pow(2, a)), avg(bops)) for _, a, b, aops, bops in nodes))
              == I, "Bob fair receipts")
        check(sum(expectation(kron(avg(aops), avg(bops)))
                  for _, a, b, aops, bops in nodes) == 1, "dummy tree mass")
        if depth == 4:
            break
        children = []
        for h, a, b, aa, bb in nodes:
            alice = not h or (h[0] == 0 and (len(h) != 3 or h[1] == 0))
            for v in (0, 1):
                children.append((h+(v,), a+int(alice), b+int(not alice),
                                 next_local(aa, h, v) if alice else aa,
                                 bb if alice else next_local(bb, h, v)))
        nodes = children
    check(max(n[1] for n in nodes)+max(n[2] for n in nodes) == 7,
          "separate maxima exceed the four-bit budget")
    # Nonproduct AF amplitudes indexed by Alice, idle Bob, external F.
    amps = [C(Q(1, 2)), C(), C(), C(0, Q(1, 2)), C(0, Q(1, 2)), C(), C(Q(-1, 2)), C()]
    def amp(a, b, f):
        return amps[4*a+2*b+f]
    total = 0
    saw_complex = False
    for h, ac, bc, aa, bb in nodes:
        d = avg(bb)
        vec = {}
        for a, b, dummy in product(range(2), repeat=3):
            # A record-dependent Bob isometry acts on the untouched port
            # and his private system. The common unitary cancels in overlap.
            u = (rot, phase, mul(rot, phase))[(sum(h)+b) % 3]
            vec[a, b, dummy] = mul(kron(aa[a], mul(u, bb[dummy])), prior)
        for a, f, ap, fp in product(range(2), repeat=4):
            val = sum(amp(a, b, f)*amp(ap, b, fp).conj()*Q(1, 2)*
                      mul(adj(vec[ap, b, dummy]), vec[a, b, dummy])[0][0]
                      for b, dummy in product(range(2), repeat=2))
            rho = sum(amp(a, b, f)*amp(ap, b, fp).conj() for b in range(2))
            target = rho*expectation(kron(mul(adj(aa[ap]), aa[a]), d))
            check(val == target, "one physical input, passive opposite isometry")
            saw_complex |= bool(val.i)
            if a == ap and f == fp:
                total += val
    check(saw_complex and total == 1, "full reference matrix and mass")

    # Section 11.4. B sends. Alice's alignment rotates the pad basis,
    # whereas both real receipts act only on the second (work) qubit.
    align = kron(rot, mat([[1], [0]]))
    receipts = (kron(I, rot), kron(I, mul(phase, X)))
    outcomes = (one, add(I, scale(-1, one)))
    new_stack = (scale(Q(3, 5), I), scale(Q(4, 5), phase))
    check(all(add(*(eff(a) for a in stack)) == I for stack in (outcomes, new_stack)),
          "both sender stacks are isometries")
    delta = [add(a, scale(-1, b)) for a, b in zip(outcomes, new_stack)]
    gram = add(*(eff(a) for a in delta))
    check(positive(add(scale(4, I), scale(-1, gram))), "sender difference bound")
    selected = []
    for p in outcomes:
        pad = kron(p, I)
        pulled = eff(mul(pad, align))
        check(pulled != p and pulled != I, "readout changes under alignment")
        square = add(*(eff(kron(mul(pad, mul(m, align)), a))
                       for m, a in zip(receipts, delta)))
        check(square == kron(pulled, gram), "projected receipt pullback")
        selected.append(square)
    check(add(*selected) == kron(I, gram), "alignment cancels after summing outcomes")


def field_mul(a, b, polynomial=7):
    ans = 0
    top = 1 << (polynomial.bit_length()-1)
    while b:
        if b & 1:
            ans ^= a
        a <<= 1
        if a & top:
            a ^= polynomial
        b >>= 1
    return ans


def grid_test():
    # Four points per graph over GF(4). The grid symbol and multiplier
    # are in GF(16) with modulus x^4+x+1.
    graphs = []
    for a, b, c in product(range(4), repeat=3):
        g = frozenset((x, a ^ field_mul(x, b ^ field_mul(x, c)))
                      for x in range(4))
        check(all(len(g & h) <= 2 for h in graphs), "graph intersections")
        graphs.append(g)
    check(len(set(graphs)) == 64, "grid count")
    tab = [[field_mul(a, b, 19) for b in range(16)] for a in range(16)]
    check(all(len(set(row)) == 16 for row in tab[1:]), "nonzero multipliers")
    # Count zeroes for all 255 nonempty binary combinations of squarefree
    # monomials in three GF(16) variables. Average multiplier afterwards.
    zeroes = [0]*256
    for x, y, z in product(range(16), repeat=3):
        mon = (1, x, y, z, tab[x][y], tab[x][z], tab[y][z], tab[tab[x][y]][z])
        sums = [0]
        for u in mon:
            sums += [v ^ u for v in sums]
        for i, value in enumerate(sums):
            if value == 0:
                zeroes[i] += 1
    check(zeroes[0] == pow(16, 3) and max(zeroes[1:]) <= 3*pow(16, 2), "group bias")
    # Exact multilinear enlargement in two variable symbols.
    for x, y in product(range(16), repeat=2):
        direct = tab[x][5 ^ tab[7][y]]
        check(direct == tab[5][x] ^ tab[7][tab[x][y]], "outside coefficients")


def binary_rank(rows):
    pivots = {}
    for value in rows:
        while value:
            k = value.bit_length()-1
            if k not in pivots:
                pivots[k] = value
                break
            value ^= pivots[k]
    return len(pivots)


def parity(x):
    return bin(x).count("1") & 1


def symp(a, b):
    return parity(((a >> 2) & b & 3) ^ ((b >> 2) & a & 3))


def rank_test():
    # Every ordered independent list of length three in four binary dimensions.
    cnt = paired = 0
    for rows in product(range(1, 16), repeat=3):
        if binary_rank(rows) < 3:
            continue
        gram = [sum(symp(a, b) << j for j, b in enumerate(rows)) for a in rows]
        radical = [t for t in range(8) if all(not parity(t & v) for v in gram)]
        check(len(radical) == 2 and binary_rank(gram) == 2, "alternating rank")
        if gram[0]:
            # Change basis while fixing the marked row. Split off its
            # symplectic plane and compare the remaining line to the kernel.
            marked, b, c = rows
            partner, rest = b ^ c, marked ^ b
            if not symp(marked, partner):
                partner, rest = rest, partner
            rest ^= symp(rest, partner)*marked ^ symp(rest, marked)*partner
            basis = (marked, partner, rest)
            check(binary_rank(basis) == 3 and
                  tuple(tuple(symp(x, y) for y in basis) for x in basis) ==
                  ((0, 1, 0), (1, 0, 0), (0, 0, 0)), "marked symplectic plane")
            coeff = radical[1]
            check(rest == ((coeff & 1)*marked ^ ((coeff >> 1) & 1)*b ^
                           ((coeff >> 2) & 1)*c), "radical after basis change")
            paired += 1
        cnt += 1
    check(cnt == 15*14*12 and paired == 15*(14*12-6*4), "symplectic enumeration")


def marginal_test():
    # A pure state on 2 x 8, with overlapping conditional vectors.
    a = mat([[1], [1], [ii], [1], [0], [0], [0], [0]])
    b = mat([[0], [0], [0], [1], [1], [ii], [1], [0]])
    joint = scale(Q(1, 8), outer(a + b))
    left, right = trace_last(joint, 8), trace_first(joint, 2)

    def spectrum(rho, vectors):
        # Determine weights independently on each marginal. Reconstruction
        # also checks that the orthogonal complement has zero spectrum.
        projections = [scale(1/tr(outer(v)).r, outer(v)) for v in vectors]
        check(mul(*projections) == scale(0, rho), "orthogonal eigenspaces")
        weights = [tr(mul(rho, p)).r for p in projections]
        check(add(*(scale(x, p) for x, p in zip(weights, projections))) == rho,
              "spectral reconstruction from partial trace")
        return weights, scale(Q(1, 2), add(*projections))

    small, flat_left = spectrum(left, (mat([[1], [1]]), mat([[1], [-1]])))
    large, flat_right = spectrum(right, (add(a, b), add(a, scale(-1, b))))
    check(small == large == [Q(5, 8), Q(3, 8)], "two Schmidt spectra")
    check(flat_left == scale(Q(1, 2), I) and tr(flat_right) == 1 and
          positive(add(scale(Q(4, 8), eye(8)), scale(-1, flat_right))) and
          not positive(add(scale(Q(3, 8), eye(8)), scale(-1, flat_right))),
          "tight flattened marginal cap")
    check(sum(abs(x-Q(1, 2)) for x in large) == Q(1, 4), "flattening cost")
    # A common mixed-state marginal admits two orthogonal joint extensions.
    bell = mat([[1], [0], [0], [1]])
    rho = scale(Q(1, 2), mul(bell, adj(bell)))
    other = sandwich(kron(Z, I), rho)
    check(trace_last(rho, 2) == trace_last(other, 2) == scale(Q(1, 2), I),
          "same marginals of the symmetric vectors")
    check(tr(mul(rho, other)) == 0, "orthogonal global states")


def trace_first(a, d):
    n = len(a)//d
    check(n*d == len(a), "partial trace dimensions")
    return array(n, n, lambda i, j: sum(a[t*n+i][t*n+j] for t in range(d)))


def outer(v):
    return mul(v, adj(v))


def nested_test():
    # C P F E. CP is flat independent of E, F purifies E.
    # The 2^{2|F|} lifting factor is necessary in this example.
    bell = mat([[1], [0], [0], [1]])
    rho = scale(Q(1, 8), kron(eye(4), outer(bell)))
    cmp = scale(Q(1, 16), eye(16))
    marginal = array(8, 8, lambda i, j: sum(
        rho[4*(i//2)+2*f+i%2][4*(j//2)+2*f+j%2] for f in range(2)))
    check(marginal == scale(Q(1, 8), eye(8)), "tracial prefix with side")
    check(positive(add(scale(4, cmp), scale(-1, rho))), "lifted cover")
    check(not positive(add(scale(3, cmp), scale(-1, rho))), "tight cover test")
    # The extra copy can be entangled with E. The tracial control
    # removes it after the transpose of the controlled shift.
    ctrl = array(4, 4, lambda a, b: int(a == (b ^ (b >> 1))))
    for p in (X, Z, Y):
        u = add(kron(mat([[1, 0], [0, 0]]), I),
                kron(mat([[0, 0], [0, 1]]), p))
        if p == X:
            check(u == ctrl, "controlled X")
        z = sandwich(kron(kron(I, mat(list(zip(*u)))), I), rho)
        reduced = array(8, 8, lambda i, j: sum(
            z[4*(i//2)+2*f+i%2][4*(j//2)+2*f+j%2] for f in range(2)))
        check(reduced == marginal, "trace after transposed controlled extra")


def complementary_test():
    # C (4) is a physical input copy, O (2) a compressed return,
    # D (2) the discarded output, A (2) a complementary flag.
    # The two purifications differ by a complex rotation on A.
    phase = mat([[1, 0], [0, ii]])
    rot = mat([[Q(3, 5), -Q(4, 5)], [Q(4, 5), Q(3, 5)]])
    cx = array(4, 4, lambda a, b: int(a == (b ^ (b >> 1))))
    swap = array(4, 4, lambda a, b: int(a == (b//2+2*(b%2))))
    chan = mul(kron(rot, phase), cx)
    v = array(32, 1, lambda i, j: chan[(i//2)%4][i//8]*Q(1, 2)
              if i % 2 == (i//8) % 2 else 0)
    check(tr(outer(v)) == 1, "canonical vector")
    flag = mul(phase, rot)
    actual = mul(kron(eye(16), flag), v)
    check(trace_last(outer(actual), 2) == trace_last(outer(v), 2),
          "same B state including the whole input copy")
    check(outer(actual) != outer(v), "different complementary labels")

    def keep_coa(w):
        # Ignore D only. Preserve C, O, A.
        return array(16, 16, lambda i, j: sum(
            w[4*(i//2)+2*t+i%2][0]*w[4*(j//2)+2*t+j%2][0].conj()
            for t in range(2)))

    def pull(j, u):
        trans = mat(list(zip(*u)))
        p = sandwich(kron(trans, eye(4)), j)
        return array(8, 8, lambda a, b: sum(
            p[8*(a//4)+4*t+a%4][8*(b//4)+4*t+b%4] for t in range(2)))

    def centered(j):
        return add(j, scale(Q(-1, 2), kron(I, trace_first(j, 2))))

    # Branch-dependent filter to a retained A input and an outside
    # reference. Test each A label only after restoring the actual state.
    filters = [mat([[1, 0], [0, ii], [0, 0], [0, 0]]),
               mat([[Q(3, 5), 0], [0, 0], [0, Q(4, 5)], [0, 0]])]
    seen = False
    for enc in (eye(4), swap, mul(cx, kron(phase, rot))):
        canonical = pull(keep_coa(v), enc)
        observed = pull(keep_coa(actual), enc)
        h = kron(eye(4), flag)
        check(observed == sandwich(h, canonical), "purification transport")
        check(centered(observed) == sandwich(h, centered(canonical)),
              "transport comparison before flag selection")
        seen |= centered(observed) != scale(0, eye(8))
        for a, filt in enumerate(filters):
            block = array(4, 4, lambda i, j: observed[2*i+a][2*j+a])
            dif = array(4, 4, lambda i, j: centered(observed)[2*i+a][2*j+a])
            check(dif == centered(block), "read actual flag, center afterwards")
            check(positive(add(I, scale(-1, mul(adj(filt), filt)))), "filter norm")
            # Verify the normalized Choi filter by direct Kraus expansion.
            work = []
            for env, pad in product(range(2), repeat=2):
                amp = array(8, 1, lambda i, j: Q(1, 2)*sum(
                    filt[i//2][raw]*chan[2*(i%2)+env][c]*flag[a][c%2]*
                    enc[c][2*raw+pad] for raw in range(2) for c in range(4)))
                work.append(outer(amp))
            check(sandwich(kron(filt, I), block) == add(*work),
                  "restore correlated extension with A and reference")
    check(seen, "nonzero transported deviations")


def list_test():
    # Bivariate version of the actual pure-power reduction and trace split.
    # GF(16) with x^4+x+1. Polynomials use low coefficients first.
    F = range(16)
    times = [[field_mul(a, b, 19) for b in F] for a in F]
    inv = [0]+[times[a].index(1) for a in range(1, 16)]

    def trim(a):
        while a and not a[-1]:
            a.pop()
        return a

    def plus(a, b):
        return trim([(a[i] if i < len(a) else 0) ^ (b[i] if i < len(b) else 0)
                     for i in range(max(len(a), len(b)))])

    def rem(a, b):
        a = list(a)
        while len(a) >= len(b):
            c = times[inv[b[-1]]][a[-1]]
            k = len(a)-len(b)
            for j, v in enumerate(b):
                a[k+j] ^= times[c][v]
            trim(a)
        return a

    def gcd(a, b):
        while b:
            a, b = b, rem(a, b)
        return [times[inv[a[-1]]][v] for v in a]

    def sq(a, b):
        tmp = [0]*(2*len(a))
        for i, t in enumerate(a):
            tmp[2*i] = times[t][t]
        return rem(trim(tmp), b)

    def roots(poly):
        x = rem([0, 1], poly)
        power = x
        for _ in range(4):
            power = sq(power, poly)
        h = gcd(poly, plus(power, x))
        if len(h) == 1:
            return []
        parts = [h]
        for c in (1, 2, 4, 8):
            acc, b = [], [0, c]
            for _ in range(4):
                acc = plus(acc, b)
                b = sq(b, h)
            split = []
            for factor in parts:
                for test in (acc, plus(acc, [1])):
                    g = gcd(factor, test)
                    if len(g) > 1:
                        split.append(g)
            parts = split
        check(all(len(f) == 2 and f[1] == 1 for f in parts), "split into linear factors")
        return [f[0] for f in parts]

    def equation(axis, rhs):
        # Reduce powers 0..9 using x^3=f(x,y), y^3=g(x,y).
        # Retain the univariate combination at every elimination.
        piv = {}
        for degree in range(10):
            row = [0]*19
            row[9+degree] = 1
            def reduce_term(i, j, c):
                if i < 3 and j < 3:
                    row[i+3*j] ^= c
                    return
                idx = int(i < 3)
                for r, s, a in rhs[idx]:
                    if a:
                        reduce_term(i-3*(1-idx)+r, j-3*idx+s, times[a][c])
            reduce_term(degree*(1-axis), degree*axis, 1)
            for i in range(9):
                if row[i]:
                    if i not in piv:
                        c = inv[row[i]]
                        piv[i] = [times[c][x] for x in row]
                        break
                    val = row[i]
                    row = [x ^ times[val][y] for x, y in zip(row, piv[i])]
            else:
                check(row[9+degree] == 1, "nonzero univariate eliminant")
                return trim(row[9:])
        raise AssertionError("dimension bound")

    cube = [times[x][times[x][x]] for x in F]
    sizes = set()
    for a, b in product(F, repeat=2):
        rhs = ([(1, 1, a), (0, 1, b), (0, 0, 1)],
               [(1, 1, b), (1, 0, a), (0, 0, a ^ b)])
        def matches(x, y):
            return (cube[x] == (times[a][times[x][y]] ^ times[b][y] ^ 1)
                    and cube[y] == (times[b][times[x][y]] ^ times[a][x] ^ a ^ b))
        xs, ys = [roots(equation(i, rhs)) for i in range(2)]
        found = {(x, y) for x, y in product(xs, ys) if matches(x, y)}
        want = {(x, y) for x, y in product(F, repeat=2) if matches(x, y)}
        check(found == want and len(xs) <= 9 and len(ys) <= 9, "exact list on the field")
        sizes.add(len(found))
    check({0, 1}.issubset(sizes) and max(sizes) >= 3, "empty, unique and tied lists")


def field_trace(x, e, poly):
    val = 0
    for _ in range(e):
        val ^= x
        x = field_mul(x, x, poly)
    check(val in (0, 1), "trace in prime field")
    return val


def trace_matrix(z, e, poly):
    def entry(a, b):
        val = field_mul(1 << a, 1 << b, poly)
        return field_trace(field_mul(z, val, poly), e, poly)
    return [sum(entry(a, b) << b for b in range(e)) for a in range(e)]


def explicit_frames_test():
    # All slopes of the trace form over three tower-sized binary fields.
    for e, poly in ((1, 3), (2, 7), (4, 19)):
        mats = [trace_matrix(z, e, poly) for z in range(1 << e)]
        for row in mats:
            for a, b in product(range(e), repeat=2):
                check((row[a] >> b) % 2 == (row[b] >> a) % 2, "isotropic frame")
        for a, b in product(range(1 << e), repeat=2):
            if a != b:
                check(binary_rank([x ^ y for x, y in zip(mats[a], mats[b])]) == e,
                      "full commutation rank")
    # Build all signed rank-one projections for u=2 as products of tests.
    def generator(j, column):
        return kron(*[paulis[int(j == k)+2*((column >> k) & 1)]
                      for k in range(2)])
    slopes = []
    for z in range(4):
        rows = trace_matrix(z, 2, 7)
        proj = []
        for signs in range(4):
            h = eye(4)
            for i, col in enumerate(rows):
                p = generator(i, col)
                h = mul(h, scale(Q(1, 2), add(eye(4), scale(pow(-1, signs >> i & 1), p))))
            check(adj(h) == h and mul(h, h) == h and tr(h) == 1, "joint test")
            proj.append(h)
        check(add(*proj) == eye(4), "exhaustive syndromes")
        slopes.append(proj)
    for z, y in product(range(4), repeat=2):
        if z < y:
            for a, b in product(slopes[z], slopes[y]):
                check(sandwich(a, b) == scale(Q(1, 4), a), "every sign overlap")
    return slopes


def erasure_test():
    # Algebraic example with u=2 and ell_z=2. It deliberately lies outside
    # the asymptotic storage condition ell_z <= u/16.
    # Four candidates match one main coordinate. Projectors do not commute.
    slopes = explicit_frames_test()
    hs = [p[(z+2) % 4] for z, p in enumerate(slopes)]
    check(mul(hs[1], hs[2]) != mul(hs[2], hs[1]), "genuine ordered tests")
    # Index first, extras second. A partial isometry on index x extra.
    def proj_label(z):
        return array(4, 4, lambda i, j: int(i == j == z))
    initial = add(*(kron(proj_label(z), h) for z, h in enumerate(hs)))
    eraser = eye(16)
    for y, h in enumerate(hs):
        shift = array(4, 4, lambda i, j: int(i == (j ^ y)))
        step = add(eye(16), kron(add(shift, scale(-1, eye(4))), h))
        eraser = mul(step, eraser)
    check(mul(adj(eraser), eraser) == eye(16), "unitary eraser on all returns")
    encoded = mul(eraser, initial)
    check(mul(adj(encoded), encoded) == initial, "exact recovery on tied sector")
    check(mul(adj(eraser), encoded) == initial, "undo complete sequence")
    flag_zero = kron(proj_label(0), eye(4))
    check(mul(flag_zero, encoded) != encoded, "residual must be transmitted")
    check(tr(mul(flag_zero, sandwich(eraser, initial))).r > 1, "nontrivial erasure")
    # A pair of candidates attains squared error 2 * overlap squared.
    h1, h2 = hs[1:3]
    def one_step(y, h):
        return add(eye(16), kron(array(4, 4, lambda i, j:
                       int(i == (j ^ y))-int(i == j)), h))
    pair = mul(one_step(2, h2), one_step(1, h1))
    for z, h in ((1, h1), (2, h2)):
        inp = kron(proj_label(z), h)
        ideal = kron(array(4, 4, lambda i, j: int(i == 0 and j == z)), h)
        diff = add(mul(pair, inp), scale(-1, ideal))
        check(mul(adj(diff), diff) == scale(Q(1, 2), inp), "sector error")
    # Main Bell coordinate v, actual qubit control and extras. Include
    # Y with its phase and a Clifford paired with its complex conjugate.
    phase = mat([[1, 0], [0, ii]])
    bell_col = mat([[1], [0], [0], [1]])
    bell_proj = scale(Q(1, 2), outer(bell_col))
    for p, f in product((X, Y), (I, phase)):
        ctrl = add(kron(proj_label(0), I), kron(proj_label(1), I),
                   kron(proj_label(2), p), kron(proj_label(3), p))
        ff = kron(f, mat([[z.conj() for z in row] for row in f]))
        ran = sandwich(mul(kron(ff, I), ctrl), kron(bell_proj, I))
        xx = sandwich(ff, kron(X, X))
        zz = sandwich(ff, kron(Z, Z))
        rebuilt = scale(0, eye(8))
        for v in paulis:
            pv = sandwich(kron(I, v), bell_proj)
            sx = tr(mul(pv, xx))
            sz = tr(mul(pv, zz))
            check(sx in (-1, 1) and sz in (-1, 1), "paired signs")
            if sz == 1:
                h = scale(Q(1, 2), add(I, scale(sx, p)))
                rebuilt = add(rebuilt, kron(pv, h))
        check(rebuilt == ran, "sector decomposition of tag range")


def data_test():
    # The same last field translates the two labels at either site.
    mul16 = [[field_mul(x, y, 19) for y in range(16)] for x in range(16)]
    effective = [raw or 1 for raw in range(16)]
    check(Counter(effective) == Counter([1] + list(range(1, 16))),
          "raw uniform multiplier doubles the atom at one")
    for alpha_eff, bias in product(effective, range(16)):
        values = {bias ^ mul16[alpha_eff][r] for r in range(16)}
        check(values == set(range(16)), "averaging all effective labels")
    # Nonempty differences for two polynomial coefficients and the last field.
    for a, b in product(range(16), repeat=2):
        if a == b == 0:
            continue
        c = Counter(mul16[x][a ^ mul16[b][y]] for x, y in product(range(16), repeat=2))
        check(max(c.values()) <= 31, "multiplier after linear polynomial")
    for x in range(1, 16):
        check(max(Counter(mul16[y][x] for y in effective).values()) == 2,
              "nonzero multiplier maximum atom")
    # Check the two syndrome formulas on a one-qubit data part
    # with one-bit computational and Fourier checks.
    for a, b, c in product(range(2), repeat=3):
        def perm(x, z, w):
            return x ^ b*w, z ^ a*x ^ c*w, w
        for x, z, w in product(range(2), repeat=3):
            u, v, f = perm(x, z, w)
            check((u ^ b*f, v ^ a*u ^ (a*b ^ c)*f, f) == (x, z, w),
                  "computational syndrome inverse")
            for p, j, h in product(range(2), repeat=3):
                check((p*u ^ j*v ^ h*f) == ((p ^ a*j)*x ^ j*z ^ (h ^ b*p ^ c*j)*w),
                      "phase syndrome by transpose")


def authentication_test():
    # Real representatives X^a Z^b suffice. Both checks use one bit.
    # In bit order (data, computational check, Hadamard check),
    # implement the encoder and the projected inverse as integer sums.
    def wire(abc, x, z, w):
        a, b, c = abc
        return 4*(x ^ b*w) + 2*(z ^ a*x ^ c*w) + w

    abc_list = list(product(range(2), repeat=3))
    pauli_list = list(product(range(8), repeat=2))
    times = Counter()
    for abc in abc_list:
        a, b, c = abc
        cols = {}
        for shift, phase in pauli_list:
            u, v, w = shift >> 2, (shift >> 1) & 1, shift & 1
            p, j, h = phase >> 2, (phase >> 1) & 1, phase & 1
            survives = (v ^ a*u ^ (a*b ^ c)*w) == (h ^ b*p ^ c*j) == 0
            col = []
            for z, f, x, out in product(range(2), repeat=4):
                acc = 0
                for r, s in product(range(2), repeat=2):
                    bit = wire(abc, x, z, r)
                    if bit ^ shift == wire(abc, out, z, s):
                        sign = parity(bit & phase) ^ f*(r ^ s)
                        acc += 1 - 2*sign
                col.append(acc)
            check(sum(k*k for k in col) == 32*int(survives),
                  "postselection agrees with the syndrome")
            if survives:
                times[shift, phase] += 1
                for old in cols.values():
                    check(sum(x*y for x, y in zip(old, col)) == 0,
                          "no cross term after averaging the two labels")
                cols[shift, phase] = col
    check(times[0, 0] == 8 and max(times[p] for p in pauli_list if p != (0, 0)) <= 4,
          "nonidentity acceptance for uniform binary matrices")

    # After removing the opposite share, the second data wire is tracial.
    # Test all four matrix units of the first part and both label rules.
    # Counts include the unnormalized Hadamard vectors of both parts.
    for mult, bias in ((1, 13), (7, 6)):
        for x, xp in product(range(2), repeat=2):
            observed, desired = Counter(), Counter()
            for r2 in range(16):
                labs = bias ^ field_mul(mult, r2, 19)
                z, f, j, h = [(labs >> i) & 1 for i in range(4)]
                for y, w, wp, u, up in product(range(2), repeat=5):
                    left = 8*wire((1, 1, 0), x, z, w) + wire((0, 1, 1), y, j, u)
                    right = 8*wire((1, 1, 0), xp, z, wp) + wire((0, 1, 1), y, j, up)
                    observed[left, right] += 1 - 2*(f*(w ^ wp) ^ h*(u ^ up))
            for z, w in product(range(2), repeat=2):
                for i in range(8):
                    left, right = (8*wire((1, 1, 0), b, z, w)+i for b in (x, xp))
                    desired[left, right] += 4
            check({p: n for p, n in observed.items() if n} == dict(desired),
                  "effective-label average on matrix units")


def coefficient_projection_test():
    # Two authenticated wires, one prior pair and two outer effects.
    # Projecting the two normalized Choi pairs recovers the pair of
    # identity coefficients before taking the common environment square.
    v = mat([[Q(3, 5)], [0], [0], [C(0, Q(4, 5))]])
    rot = mat([[Q(3, 5), -Q(4, 5)], [Q(4, 5), Q(3, 5)]])
    phase = mat([[1, 0], [0, ii]])
    e0 = scale(Q(1, 2), add(I, Z))
    e1 = add(I, scale(-1, e0))
    a = add(kron(e0, rot), kron(e1, X))
    b = add(kron(e0, phase), kron(e1, rot))
    def identity_coeff(z):
        return scale(Q(1, 2), trace_first(z, 2))
    target = mul(kron(identity_coeff(a), identity_coeff(b)), v)
    def block(z, i):
        return array(2, 2, lambda j, k: z[2*i+j][2*i+k])
    amplitude = scale(Q(1, 4), add(*(mul(kron(block(a, i), block(b, j)), v)
                                      for i, j in product(range(2), repeat=2))))
    check(amplitude == target, "paired normalized Bell coefficient")
    effects = [kron(e0, I), kron(e1, I)]
    mass = sum(tr(sandwich(p, outer(amplitude))) for p in effects)
    check(mass == tr(outer(target)) and 0 < mass.r < 1, "sum over disjoint trials")


def color_test():
    # The four involutions and the pair-completion identity of Appendix D.
    f = range(16)
    tab = [[field_mul(x, y, 19) for y in f] for x in f]
    inv = [0]+[next(y for y in f if tab[x][y] == 1) for x in range(1, 16)]

    def trace(x):
        r = 0
        for _ in range(4):
            r ^= x
            x = tab[x][x]
        return r

    ones = [x for x in f if trace(x) == 1]
    check(len(ones) == 8, "trace-one hyperplane")
    theta = ones[0]
    a0 = next(x for x in ones if tab[theta][x] in ones)
    a1 = tab[theta][a0]
    adv = [x for x in ones if x not in (a0, a1)]
    for x, z in product(f, repeat=2):
        if x != z:
            check(any(tab[x ^ y][tab[x ^ z][y ^ z]] in (1, theta, 1 ^ theta)
                      for y in f), "completion at every distinct pair")

    def nbr(x, advice):
        return [x ^ 1] + [tab[p][inv[x]] for p in (a0, a1, advice)]

    for a, b in product(adv, repeat=2):
        if a == b:
            continue
        used = {(0, 0)}
        pending = list(used)
        while pending:
            x, y = pending.pop()
            for pt in zip(nbr(x, a), nbr(y, b)):
                if pt not in used:
                    pending.append(pt)
                    used.add(pt)
        check(len(used) == 256, "transitive paired action in GF(16)")


# Additional tests for the two delays, product word, local split and pairings.

def sign(x):
    return 1 - 2*parity(x)


def product_word_test():
    q = 16
    tab = [[field_mul(u, v, 19) for v in range(q)] for u in range(q)]
    for a in tab[1:]:
        check(sorted(a) == list(range(q)), "conditional field uniformity")
    for k in range(1, q):
        rows = [[sign(k & x) for x in row] for row in tab]
        for i, j in product(range(q), repeat=2):
            check(sum(v*w for v, w in zip(rows[i], rows[j])) == q*(i == j),
                  "unitary product character matrix")
    # Guess-dependent vectors. Compare the true and independent word
    # using the full indicator expansion, including the zero row.
    def f(w, u, v):
        left = (sign((w + 3) & u), ii*sign((w + 5) & u))
        right = (ii*sign((w+2) & v), sign((w+5) & v))
        return sum(coerce(x).conj()*y for x, y in zip(left, right))
    true = fresh = expansion = C(0)
    for u, v in product(range(q), repeat=2):
        z = tab[u][v] & 3
        true += f(z, u, v)
        for w in range(4):
            term = f(w, u, v)
            fresh += term
            expansion += sum(sign(k & (z ^ w)) for k in range(1, 4))*term
    check(4*true - fresh == expansion and expansion != 0, "guessed-word expansion")


def affine_mask_test():
    # Algebraic example over GF(8). Here v=3 is outside the dyadic design.
    # Test every linear sign on the two seed fields.
    masks = []
    for z in range(64):
        x, y = z & 7, z >> 3
        xy = field_mul(x, y, 11)
        masks.append(xy | (field_mul(xy, x, 11) << 3))
    for ch in range(1, 64):
        vals = [sign(ch & p) for p in masks]
        had = list(vals)
        for i in range(6):
            for j in range(64):
                t = j ^ (1 << i)
                if t > j:
                    had[j], had[t] = had[j]+had[t], had[j]-had[t]
        check(max(map(abs, had)) <= 16, "mask with added linear sign")
        # Every one-bit linear level set, with subnormalized weights.
        for k in range(64):
            for bit in (0, 1):
                direct = sum(vals[j] for j in range(64) if parity(k & j) == bit)
                check(2*direct == had[0]+pow(-1, bit)*had[k] and abs(direct) <= 16,
                      "one-bit restricted sum and Walsh expression")
        for a, b in ((5, 43), (7, 7), (2, 16), (36, 17)):
            for fiber in range(4):
                sel = [j for j in range(64)
                       if (parity(a & j) | (parity(b & j) << 1)) == fiber]
                val = sum(vals[j] for j in sel)
                expected = (had[0] + sign(fiber & 1)*had[a] + sign(fiber & 2)*had[b]
                            + sign(fiber)*had[a ^ b])
                check(4*val == expected and abs(val) <= 16, "two-bit affine fiber")

    # Rectangular coefficients with complex entries. The zero character
    # cancels against the full Pauli with the SAME subnormalized mass.
    blocks = [array(3, 2, lambda a, b: C(a + j - 2*b, 1-b-j))
              for j in range(4)]
    op = add(*(kron(p, block) for p, block in zip(paulis, blocks)))

    def action(mask):
        p = paulis[mask & 3]
        return mul(kron(p, eye(3)), mul(op, kron(p, I)))

    images = [action(j) for j in range(4)]
    uniform = scale(Q(1, 4), add(*images))
    check(uniform == kron(I, blocks[0]), "rectangular full twirl")
    gram = trace_first(mul(adj(op), op), 2)
    for bit in range(2):
        weights = Counter(masks[j] & 3 for j in range(64) if parity(37 & j) == bit)
        err = scale(Q(1, 64), add(*(scale(weights[j], add(images[j], scale(-1, uniform)))
                                   for j in range(4))))
        bound = add(scale(Q(1, 16), gram), scale(-1, trace_first(mul(adj(err), err), 2)))
        check(positive(bound), "weighted rectangular Pauli square")


def tag_cut_test():
    # Appendix I. One evaluation bin, two tags, r=10, tau=4.
    # One word is distinguished. All other words have identical blocks.
    cap, cutoff, copies = Q(1, 1024), Q(1, 32), 1024
    low = (scale(Q(1, 2), add(I, Z)), scale(Q(1, 2), add(I, X)))
    high = tuple(add(I, scale(-1, p)) for p in low)
    bins = tuple(add(scale(cutoff/2, p), scale(2*cutoff, h))
                 for p, h in zip(low, high))
    first = (scale(cap, low[0]), scale(cap, high[0]))
    other = tuple(scale(Q(1, copies), add(s, scale(-1, x)))
                  for s, x in zip(bins, first))
    for word in (first, other):
        check(all(positive(x) for x in word) and
              positive(add(scale(cap, I), scale(-1, add(*word)))), "initial word cap")
    for p, h, s in zip(low, high, bins):
        check(mul(s, p) == scale(cutoff/2, p) and mul(s, h) == scale(2*cutoff, h),
              "low and high spectral subspaces")

    def cut(blocks):
        return add(*(sandwich(p, x) for p, x in zip(low, blocks)))

    check(cut(first)[0][0] == 5*cap/4, "tag cuts can violate the word cap")
    total = add(cut(first), scale(copies, cut(other)))
    check(total == cut(bins) and positive(add(add(*bins), scale(-1, total))) and
          positive(add(I, scale(-1, add(*bins)))), "aggregate bound on one support")
    # Two positive right blocks repeated over tags. Use normalized trace.
    tail = (scale(Q(1, 64), add(I, Y)), scale(Q(1, 128), add(I, Z)))
    direct = sum(n * tr(mul(sandwich(p, x), c)).r / 2
                 for c in tail for n, word in ((1, first), (copies, other))
                 for p, x in zip(low, word))
    check(direct == sum(tr(mul(total, c)).r / 2 for c in tail) <=
          sum(tr(c).r / 2 for c in tail), "right tail counted once")


def spectral_split_test():
    tag_cut_test()
    # Real input dimension 4, including one classical wire, output dimension 2.
    # The other input undergoes a coherent isometry with two return values.
    def entry(o, e, j):
        if e//2 != j//2:
            return 0
        if j % 2 == 0:
            return int((o, e % 2) == (0, 0))
        return {(0, 1): Q(4, 5), (1, 0): ii*Q(3, 5)}.get((o, e % 2), 0)
    full = array(8, 4, lambda i, j: entry(i//4, i % 4, j))
    check(mul(adj(full), full) == eye(4), "full column")
    # W has the copy last. The two rows give the two orthogonal eigenvectors.
    w = array(32, 1, lambda i, j: full[i//4][i % 4]*Q(1, 2))
    a, b = w[:16], w[16:]
    m = add(outer(a), outer(b))
    la, lb = tr(outer(a)).r, tr(outer(b)).r
    check(la > Q(1, 2) > lb and la+lb == 1 and mul(adj(a), b)[0][0] == 0,
          "two strict spectral bands")
    p = scale(1/la, outer(a))
    check(mul(p, p) == p and mul(m, p) == scale(la, p), "high spectral projection")
    high = mul(kron(I, p), w)
    low = add(w, scale(-1, high))
    check(positive(add(scale(Q(1, 2), eye(16)), scale(-1, trace_first(outer(low), 2)))),
          "low horizontal bound")

    def unfold(z):
        return array(8, 4, lambda i, j: 2*z[4*i+j][0])
    vh, vl = unfold(high), unfold(low)
    check(add(vh, vl) == full, "unfolded amplitude sum")
    terminal = array(4, 64, lambda e, j: 2*p[4*e+j % 4][j//4])
    g = mul(terminal, adj(terminal))
    check(g == scale(4, trace_last(p, 4)), "terminal norm identity")
    check(positive(add(scale(4, eye(4)), scale(-1, g))), "terminal squared norm cap")
    check(mul(kron(I, terminal), kron(high, eye(4))) == vh, "physical high factorization")
    v = mat([[Q(3, 5)], [ii*Q(4, 5)], [0], [0]])
    coherent = trace_last(sandwich(full, outer(v)), 4)
    incoherent = trace_last(add(sandwich(vh, outer(v)), sandwich(vl, outer(v))), 4)
    check(tr(coherent) == tr(incoherent) == 1 and coherent != incoherent,
          "dephasing the split changes the return")


def crossed_test():
    # Two nonidentical prepared arms. Matrices use input a,b,f with
    # independent copies of the two local memory systems, each of size two.
    # Output test couples both returns and the reference.
    rot = mat([[Q(3, 5), ii*Q(4, 5)], [ii*Q(4, 5), Q(3, 5)]])
    ph = mat([[1, 0], [0, ii]])
    cx = array(4, 4, lambda i, j: int(i == (j ^ (j >> 1))))
    f = mul(kron(rot, X), cx)                # (a,m) -> (o_A,e_A)
    g = mul(cx, kron(ph, rot))               # (b,m) -> (o_B,e_B)
    s = scale(Q(3, 5), add(I, scale(ii, X)))         # fixed a,m -> e_A below
    t = mul(ph, rot)
    sa = array(2, 4, lambda i, j: s[i][j % 2] * Q(1+j//2, 3))
    tb = array(2, 4, lambda i, j: t[i][j//2] * Q(2-j % 2, 3))
    h = mul(kron(rot, cx), kron(cx, ph))
    # a,b,reference can be entangled and need not have flat marginals.
    psi = [C(1, 0), C(0, 1), C(0), C(2), C(-1), C(0), C(0, 2), C(1, 1)]
    # k carries the B prepared output z and b-memory w. Bra has A output x.
    ket = {(a, b, r, m, z, w): psi[4*a+2*b+r]*rot[m][z]*ph[z][w]
           for a, b, r, m, z, w in product(range(2), repeat=6)}
    bra = {(a, b, r, x, y, n): psi[4*a+2*b+r]*t[x][y]*rot[y][n]
           for a, b, r, x, y, n in product(range(2), repeat=6)}
    def contraction(u, v):
        # Classical inputs control the local columns and the input
        # restrictions of the opposite terminal maps.
        fa = mul(f, kron(paulis[u], I))
        gb = mul(g, kron(paulis[v], I))
        ss = mul(sa, kron(paulis[u], ph))
        tt = mul(tb, kron(paulis[v], X))
        fk, gbv = {}, {}
        for x, z, r, e, b, w in product(range(2), repeat=6):
            fk[x,z,r,e,b,w] = sum(fa[2*x+e][2*a+m]*ket[a,b,r,m,z,w]
                                  for a,m in product(range(2), repeat=2))
        for x, z, r, a, y, e in product(range(2), repeat=6):
            gbv[x,z,r,a,y,e] = sum(gb[2*z+e][2*b+n]*bra[a,b,r,x,y,n]
                                   for b,n in product(range(2), repeat=2))
        # First do both terminals, then apply the return test.
        vk = array(8, 4, lambda j, l: sum(
            tt[l%2][2*b+w]*fk[j//4,(j//2)%2,j%2,l//2,b,w]
            for b,w in product(range(2),repeat=2)))
        vb = array(8, 4, lambda j, l: sum(
            ss[l//2][2*a+y]*gbv[j//4,(j//2)%2,j%2,a,y,l%2]
            for a,y in product(range(2),repeat=2)))
        direct = tr(mul(adj(vb), mul(h, vk)))
        # Move S* to the ket and T* to the bra, retaining both memories.
        k2 = array(8, 16, lambda j, l: sum(
            ss[e][l//4].conj()*fk[j//4,(j//2)%2,j%2,e,(l//2)%2,l%2] for e in range(2)))
        b2 = array(8, 16, lambda j, l: sum(
            tt[e][l%4].conj()*gbv[j//4,(j//2)%2,j%2,l//8,(l//4)%2,e] for e in range(2)))
        moved = tr(mul(adj(mul(adj(h), b2)), k2))
        check(moved == direct, "crossed pairing with a joint reference test")
        return direct
    values = [contraction(u,v) for u,v in product(range(4), repeat=2)]
    check(len(set(repr(z) for z in values)) > 3 and any(z.i for z in values),
          "nontrivial crossed terms")


def mixed_difference_test():
    # Test the four terms on a non-product state with a reference qubit.
    vec = mat([[Q(3,5)], [0], [0], [0], [0], [0], [ii*Q(12,25)], [Q(16,25)]])
    rho = outer(vec)
    check(tr(rho) == 1, "source norm")
    def twirl(z, side):
        return scale(Q(1,4), add(*(sandwich(kron(kron(I, p) if side else kron(p, I), I), z)
                                  for p in paulis)))
    a, b = twirl(rho, 0), twirl(rho, 1)
    c = twirl(a, 1)
    check(c == twirl(b, 0) == scale(Q(1,4), kron(eye(4), trace_first(rho, 4))),
          "both sites replaced, actual reference")
    mixed = add(rho, scale(-1, a), scale(-1, b), c)
    zero = scale(0, eye(8))
    check(mixed != zero and twirl(mixed,0) == zero and twirl(mixed,1) == zero,
          "either complete twirl kills the mixed term")
    # Prove by testing on a spanning basis as well. On AB, a single-site
    # depolarization on basis units is just diagonal matching and a sum.
    def replace(z, idx):
        out = Counter()
        for (i,j), weight in z.items():
            if ((i ^ j) & idx) == 0:
                out[i,j] += weight
                out[i ^ idx, j ^ idx] += weight
        return out  # twice the unnormalized action
    def difference(z, idx):
        out = Counter({ij: 2*v for ij,v in z.items()})
        out.subtract(replace(z, idx))
        return out
    for i,j in product(range(8), repeat=2):
        z = difference(difference({(i,j): 1}, 2), 4)
        check(not any(replace(z, 2).values()) and not any(replace(z, 4).values()),
              "matrix unit cancellation")


def projected_reference_test():
    # Algebra with a classical center (bit 2), an untouched matrix
    # factor (bit 1), and a discarded multiplicity (bit 0).
    # Project a normalized Bell input on the physical half. The reference
    # has copies of the center and the matrix factor. Conditional reference
    # channels are a phase and a rotation. Test every complex matrix block.
    u = [mat([[1,0],[0,ii]]), mat([[Q(3,5),-Q(4,5)],[Q(4,5),Q(3,5)]])]
    def bell_block(i, j, r, s):
        return Q(int(i//4 == j//4 and i%2 == j%2 and r//2 == s//2
                     and i//2 == r and j//2 == s), 8)
    def through_reference(i,j,b,d):
        return sum(bell_block(i,j,r,s)*u[r//2][b][r%2]*u[s//2][d][s%2].conj()
                   for r,s in product(range(4),repeat=2))
    x = array(16,16,lambda i,j: through_reference(i//2,j//2,i%2,j%2))
    def target(i,j,b,d):
        if i//4 != j//4 or i%2 != j%2:
            return 0
        return u[i//4][b][(i//2)%2]*u[j//4][d][(j//2)%2].conj()*Q(1,8)
    check(x == array(16,16,lambda i,j:target(i//2,j//2,i%2,j%2)),
          "conditional reference map reproduces extension")
    check(positive(x) and trace_last(x,2)==scale(Q(1,8),eye(8)) and
          trace_first(x,8)==scale(Q(1,2),I), "matrix sector and center normalization")
    # Three-qubit label space with one central direction.
    labels = [0, 2, 16, 18, 32, 34, 48, 50]
    def pairing(x,y):
        return parity(((x & 7) & (y >> 3)) ^ ((y & 7) & (x >> 3)))
    rad = [x for x in labels if all(pairing(x,y)==0 for y in labels)]
    check(rad == [0, 32], "nontrivial center")
    perp = [x for x in range(64) if all(pairing(x,y)==0 for y in labels)]
    for v in range(64):
        check(sum(pow(-1, pairing(v,x)) for x in perp) == len(perp)*int(v in labels),
              "projection as a twirl")


def tag_pullback_test():
    # A computational ancilla can be an arbitrary density in the copy formula.
    # A non-real pure state makes transposition necessary.
    z = mat([[1],[ii]])
    tag = scale(Q(1, 2), outer(z))
    gate = array(4,4,lambda i,j: int(i == (j ^ (j >> 1))))
    gate = mul(gate,kron(I,mat([[1,0],[0,ii]])))
    ks = [array(2,4,lambda i,j:gate[2*r+i][j]) for r in range(2)]
    jj = normalized_choi(ks)
    def pull(b):
        return array(4,4,lambda a,c:sum(
            2*b[i][j]*jj[4*(a//2)+2*i+a%2][4*(c//2)+2*j+c%2]
            for i,j in product(range(2),repeat=2)))
    # tr_copy[tag^T J] has the coefficient tag[i,j] on J_ij.
    raw = [mul(k, kron(I, z)) for k in ks]
    check(pull(tag)==scale(Q(1,2),normalized_choi(raw)), "nonreal ancilla pullback")
    check(pull(tag)!=pull(mat(list(zip(*tag)))), "transpose convention matters")
    check(trace_last(pull(tag),2)==scale(Q(1,2),I), "tracial copy preserved")
    # Check the tracial frame average, allowing nontracial individual tags.
    second = add(I,scale(-1,tag))
    check(scale(Q(1,2),add(pull(tag),pull(second)))==pull(scale(Q(1,2),I)),
          "averaging the known frame tags")


def rate_test():
    def widths(kap, rate, size):
        # Start inside the first construction's interval for mu, then leave slack.
        half = Q(1, 2)
        lower = max(rate/2, 2*rate-half)
        upper = min(rate, half-kap)
        check(lower < upper, "open interval for mu")
        mu = (lower+upper)/2
        pref = (rate-mu+min(mu,half-rate))/2
        slack = min(mu-rate/2,rate-mu,half-kap-mu,mu-pref,half-rate-pref,
                    mu+pref-rate)/128
        check(slack>0,"nonzero design reserve")
        n,k,p = (int(size*f) for f in (mu,rate,pref))
        b = int(2*kap*size)
        s = int(size*slack)
        m1,m,e = n+4*s,n+8*s,size//2-24*s
        d1,d,h = 4*s,8*s,s
        # Synthetic widths for inequalities only. Integer division need
        # not make a, u, v, t tower degrees. H is a proxy for tag overhead.
        u = s//(pow(2, 50))
        a = s//(pow(2, 10))
        v = a//(pow(2, 10))
        cutoff = v//128
        t = cutoff//(pow(2, 16))
        H = 2*(t//16)
        q = n+H//2+2*t
        ell = 4*v+3*(a//128)+H+2*t
        w = size//2-2*u
        check(0<n<k<2*n and a<d1<d and q<m1<m<e, "storage nesting")
        check(2*(m+d)+b<size and e+d+h+2*u<w and 2*(2*u+h+d+m+s)+b+48*u<2*w,
              "traffic and outer circuit")
        check(0<p<m and p+k+1<e and k+m-p<2*n and 2*k+2*(m-p)<4*n,
              "two-step Choi margins")
        check(2*d1+h+1<2*d and 2*m1+h+1<2*m and
              3*a+1<2*d1 and 2*q+a+1<2*m1, "two classical replies")
        check(2*k-2*n+s < k, "projected logical algebra")
        check(0<4*H<t and cutoff>10000*t and ell*8<a and H//2+2*t<cutoff//2,
              "word and low-column reserves")
        log_loss = 3*cutoff+4
        check(log_loss+ell<a//2 and log_loss+2*t+(1+H+2*t)//2 < v,
              "scalar exponential comparisons")
    half = Q(1,2)
    for j in range(840):
        kap = Q(j,1680)
        lim = min((1-kap)/2,1-2*kap)
        baseline = half-kap  # Peng and Wu, Theorem D
        # The auxiliary curve is only a numerical comparator.
        # Its attainability is neither assumed nor tested.
        auxiliary = max(baseline,min((3-kap)/8,1-2*kap))
        ceiling = min(half,1-2*kap)
        check(lim-baseline == min(kap/2,half-kap), "gain over the published baseline")
        check((auxiliary < lim) == (0<kap<Q(1,3)), "auxiliary comparison interval")
        check((lim == ceiling) == (kap == 0 or kap>=Q(1,3)), "first construction meets the ceiling")
        if kap<Q(1,3):
            check(lim-auxiliary == min(kap/2,(1-3*kap)/8), "auxiliary difference")
            check(ceiling-lim == min(kap/2,(1-3*kap)/2), "first-construction gap")
        for r in (half,Q(99,100),Q(999999,1000000)):
            widths(kap,r*lim,pow(2, 384)+j%3-1)
    for kap,goal in ((Q(1,7),Q(3,7)),(Q(1,4),Q(3,8)),(Q(3,10),Q(7,20)),
                     (Q(1,3),Q(1,3)),(Q(2,5),Q(1,5))):
        check(min((1-kap)/2,1-2*kap)==goal, "first-construction lower bound")


def subspace_history_test():
    """All two-wire label spaces, including centers and dependent row lists."""
    def span(rows):
        group = {0}
        for r in rows:
            group |= {x ^ r for x in group}
        return frozenset(group)

    labels = range(16)
    spaces = {span(rows) for rows in product(labels, repeat=3)}
    spaces.add(frozenset(labels))
    check(Counter(map(len, spaces)) == {1: 1, 2: 15, 4: 35, 8: 15, 16: 1},
          "two-qubit subspace counts")
    ops = [kron(paulis[(x >> 1 & 1) + (x >> 2 & 2)],
                paulis[(x & 1) + (x >> 1 & 2)]) for x in labels]
    phases = [C(1), ii, C(-1), -ii]
    # Look up products by explicit complex matrix multiplication.
    def key(a):
        return tuple((z.r, z.i) for row in a for z in row)
    table = {key(scale(z, op)): (x, j) for x, op in enumerate(ops)
             for j, z in enumerate(phases)}
    times = [[table[key(mul(a, b))] for b in ops] for a in ops]
    for space in spaces:
        for b in space:
            # Each column of left multiplication by P_b has one nonzero term.
            summed = 0
            for y in space:
                x, phase = times[b][y]
                out, phase2 = times[x][y]
                check(x in space and out == b, "left regular representation")
                summed += phases[(phase + phase2) % 4]
            check(summed == len(space), "history right inverse, including phases")
    gate = {}
    for r, x in product(labels, repeat=2):
        u = add(eye(4), scale(ii, ops[r]))
        y, phase = table[key(scale(Q(1, 2), sandwich(u, ops[x])))]
        check(y == (x ^ (r if symp(x, r) else 0)), "Pauli transvection")
        gate[r, x] = (y, phase)
    for a, b in product(labels, repeat=2):
        code, image = [], []
        for x in labels:
            y, l = gate[a, x]
            z, h = gate[b, y]
            code.append(symp(x, a) + 2*symp(y, b))
            image.append((z, (l+h) % 4))
        for x, y in product(labels, repeat=2):
            check(code[x ^ y] == code[x] ^ code[y], "linear row record")
            if code[x] == code[y]:
                z, h = times[image[y][0]][image[x][0]]
                check((z, (h+image[x][1]-image[y][1]) % 4) == times[y][x],
                      "pinched history keeps the exact relative phase")
        for space in spaces:
            perp = {x for x in space if not (symp(x, a) or symp(x, b))}
            fibers = Counter(code[x] for x in space)
            check(perp == {x for x in space if not code[x]} and
                  set(fibers.values()) == {len(perp)}, "equal coset weights")


def quotient_pairing_test():
    """Walsh inversion, both one-sided caps and the prefix distribution."""
    for m, polynomial in ((2, 7), (3, 11), (4, 19)):
        q = 1 << m
        field, words = range(q), range(q*q)
        tab = [[field_mul(x, y, polynomial) for y in field] for x in field]
        char = [[1-2*field_trace(u, m, polynomial) for u in row] for row in tab]
        # A word is numerator followed by denominator, with the prefix on the left.
        h = [tab[x % q].index(x // q) if x % q else 0 for x in words]
        dual = [h[(z % q)*q + z//q] for z in words]
        chars = [[char[z//q][x//q]*char[z % q][x % q] for x in words] for z in words]
        for z, row in enumerate(chars):
            bins = [0]*q
            for x, c in enumerate(row):
                bins[h[x]] += c
            for t in field:
                check(bins[t] == q*(z == 0)+q*(dual[z] == t)-1,
                      "Fourier coefficient of every quotient fiber")
        for c in range(m+1):
            support = [p << (2*m-c) for p in range(1 << c)]
            mass = 0
            for y in words:
                bins = Counter(h[x ^ y] for x in support)
                mass += sum(abs(q*bins[t] - len(support)) for t in field)
            actual = Q(mass, q*q*q*len(support))
            bound = 2*(1-Q(1, q))*(1-Q(1 << c, q)) + Q(2, q)*(1-Q(1, q))
            check(actual == bound, "conditional quotient distance including denominator zero")

        # One coordinate is an outcome. On the uncapped arm the source ranges
        # over q orthogonal vectors. The other input is a single fixed vector.
        c = 2*m-1
        signs_a = [1-2*parity((p*p+5*p+1) & 23) for p in range(1 << c)]
        signs_b = [1-2*parity((y*y+3*y+5) & 45) for y in words]
        for g, left, right in [(0, 0, 0)]+[(1, x, y) for x, y in product(range(2), repeat=2)]:
            xs = [x for x in words if x >> (2*m-g) == left]
            ys = [y for y in words if y >> (2*m-g) == right]
            na, nb = len(xs)//2, len(ys)
            for capped_a in (True, False):
                # Matrices are signed coordinate functionals. Use a sentinel q
                # for the fixed arm. A contributes a sign and weight 1/2 per d.
                aa = [(x, q if capped_a else (x >> 1) % q, signs_a[x//2]*sign(x & 1))
                      for x in xs]
                bb = [(y, (y ^ (y >> 3)) % q if capped_a else q, signs_b[y]) for y in ys]
                def transform(entries, row):
                    coeff = [0]*(q+1)
                    for x, j, w in entries:
                        coeff[j] += row[x]*w
                    return coeff
                square_a, square_b = [0]*(q+1), [0]*(q+1)
                direct = sum(a*b*(q*(h[x ^ y] == (j if capped_a else i))-1)
                             for x, i, a in aa for y, j, b in bb)
                transformed = picked = 0
                for z, row in enumerate(chars):
                    u, v = transform(aa, row), transform(bb, row)
                    for t in range(q+1):
                        square_a[t] += pow(u[t], 2)
                        square_b[t] += pow(v[t], 2)
                    free, fixed = (v, u[q]) if capped_a else (u, v[q])
                    picked += pow(free[dual[z]], 2)
                    transformed += fixed*(q*free[dual[z]]-sum(free[:q]))
                check(q*direct == transformed, "signed quotient pairing by two calculations")
                # The row matrices have diagonal summed Gram matrices by orthogonality.
                for data, sums in ((aa, square_a), (bb, square_b)):
                    counts = Counter(j for _, j, _ in data)
                    check(all(sums[t] == q*q*counts[t] for t in range(q+1)),
                          "operator Parseval on the row domain")
                check(picked <= sum((square_b if capped_a else square_a)[:q]),
                      "sum over source states on only one vector")
                check(pow(Q(direct, 2*na*nb*q), 2) <= 4*q*Q(1 << (2*g), 1 << c),
                      "one-reference estimate, squared")
    # The prefix product enters the first effective label. Test two field
    # coefficients as well as both zero-to-one multipliers.
    for du, a0, a1, dg in product(range(4), repeat=4):
        if not (du or a0 or a1 or dg):
            continue
        atoms = Counter(field_mul(alpha or 1, du) ^
                        field_mul(v, a0 ^ field_mul(w, a1)) ^ field_mul(gamma or 1, dg)
                        for alpha, v, w, gamma in product(range(4), repeat=4))
        check(max(atoms.values()) <= 128, "changed label with product binding")


def prepared_report_test():
    """A corrected copy, diagonal delay and one cut across all prefixes."""
    gram = lambda a: mul(adj(a), a)
    def le(a, b):
        return positive(add(b, scale(-1, a)))
    r = mat([[Q(1, 2), Q(1, 3)], [0, ii*Q(1, 2)]])
    w = mat([[Q(3, 5), ii*Q(4, 5)], [ii*Q(4, 5), Q(3, 5)]])
    check(gram(w) == I and le(gram(r), I), "copy fixture")
    for t in (Q(1, 4), Q(1, 16), Q(1, 64)):
        z = add(outer(r), scale(t, I))
        det = z[0][0]*z[1][1]-z[0][1]*z[1][0]
        check(det.i == 0 and det.r > 0, "resolvent determinant")
        inv = scale(1/det.r, mat([[z[1][1], -z[0][1]], [-z[1][0], z[0][0]]]))
        p = mul(outer(r), inv)
        tmap = mul(adj(r), mul(inv, w))
        check(positive(p) and le(p, I) and mul(p, w) == mul(r, tmap),
              "factoring the corrected column")
        check(le(gram(tmap), scale(1/(4*t), I)) and
              le(gram(mul(add(I, scale(-1, p)), r)), scale(t/4, I)),
              "both resolvent bounds")
    # Apply each instrument outcome to the physical half of a Bell pair
    # and the work. The remaining registers are the copy and a spectator.
    bell = scale(Q(1, 2), outer(mat([[1], [0], [0], [1]])))
    prior = kron(bell, bell)
    rot = mat([[Q(3, 5), Q(4, 5)], [Q(4, 5), -Q(3, 5)]])
    instrument = (kron(mat([[1, 0]]), I), kron(mat([[0, 1]]), rot))
    check(add(*(gram(k) for k in instrument)) == eye(4), "complete instrument")
    copy = []
    for k in instrument:
        result = sandwich(kron(kron(I, k), I), prior)
        reduced = array(4, 4, lambda i, j: sum(
            result[4*(i//2)+2*h+i%2][4*(j//2)+2*h+j%2] for h in range(2)))
        check(le(reduced, scale(Q(1, 4), eye(4))), "individual tracial copy cover")
        copy.append(reduced)
    check(add(*copy) == scale(Q(1, 4), eye(4)), "sum over reports")
    # A four-dimensional input has a prefix p and a data bit x.
    # Two orthogonal copied prefixes have identical weights. Compute the block norm in a diagonal example by summation.
    weights = [Q(1, 10), Q(1, 5), Q(3, 10), Q(2, 5)]
    bell = mat([[Q(1, 2)]]*4)
    dephased = array(4, 4, lambda i, j: outer(bell)[i][j] if i//2 == j//2 else 0)
    check(dephased == kron(scale(Q(1, 2), I), scale(Q(1, 2), mat([[1, 1], [1, 1]]))),
          "dephasing the active word copy")
    side = sum(weights)/4
    check(sum(abs(w-side) for w in weights) ==
          sum(sum(abs(2*weights[2*p+x]-2*side) for x in range(2))/2
              for p in range(2)), "diagonal block norm has Bell weights")

    # p=0 stores x in the environment, p=1 sends x to the return.
    # Retain p coherently and make a single projection for both choices.
    full = array(8, 4, lambda i, j: int(i == (j if j < 2 else 2+4*(j % 2))))
    check(gram(full) == eye(4), "assembled prefix isometry")
    inserted = array(32, 1, lambda i, j: full[i//4][i % 4]*Q(1, 2))
    a, b = inserted[:16], inserted[16:]
    marginal = add(outer(a), outer(b))
    cut = scale(Q(4, 3), outer(a))
    check(mul(cut, cut) == cut and mul(marginal, cut) == scale(Q(3, 4), cut)
          and mul(marginal, b) == scale(Q(1, 4), b), "common spectral bands")
    prefix = array(16, 16, lambda i, j: int(i == j and i % 4 < 2))
    check(mul(prefix, cut) != mul(cut, prefix), "cut genuinely mixes prefixes")
    low = mul(kron(I, add(eye(16), scale(-1, cut))), inserted)
    check(le(trace_first(outer(low), 2), scale(Q(1, 2), eye(16))),
          "low horizontal bound on assembled input")
    unfolded = array(8, 4, lambda i, j: 2*low[4*i+j][0])
    recombined = scale(Q(1, 4), sum_of_columns(unfolded, range(4)))
    check(recombined == trace_last(outer(low), 4), "average after the single cut")
    check(recombined != scale(Q(1, 2), sum_of_columns(unfolded, range(2))),
          "one fixed prefix need not give the assembled mixture")
    # The entire smaller sender's output must be retained before tracing
    # the late isometry. A swapped qubit has a detectable reference.
    pair = scale(Q(1, 2), outer(mat([[1], [0], [0], [1]])))
    check(tr(mul(pair, pair)) == 1 and tr(mul(pair, scale(Q(1, 4), eye(4)))) == Q(1, 4),
          "Bell test for a single late output")


def sum_of_columns(a, indices):
    return add(*(outer(tuple((row[j],) for row in a)) for j in indices))


def four_row_cost(m0, tag, t):
    """Exponent B_4 in Section 2.2, for projection width m0 and total tag H."""
    return 200*(m0+tag+2*t+1)


def prefix_rate_test():
    """Compare both sufficient width tests with the two analytic crossings."""
    half = Q(1, 2)
    new, full = Q(15, 46), Q(17, 52)
    check(full-new == Q(1, 1196) and new < full < Q(1, 3), "crossing displacement")
    def gain(kap, cost):
        return max(0, 4*kap-1)/(4*Q(cost))
    def curve(kap, cost):
        return min(1-2*kap, (1-kap)/2+gain(kap, cost))
    for cost, edge in [(7, new), (8, full)]:
        check(gain(edge, cost) == (1-3*edge)/2, "intersection with communication bound")
    check(curve(Q(3, 10), 7) == Q(5, 14) and curve(new, 7) == Q(8, 23),
          "two landmark rates")
    u, v = Q(27, 100), Q(3, 10)
    slopes = [(curve(v, j)-curve(u, j))/(v-u)+half for j in (7, 8)]
    check(slopes == [Q(1, 7), Q(1, 8)] and slopes[0]/slopes[1]-1 == Q(1, 7),
          "relative change of the excess slope")
    eps = Q(1, pow(10, 9))
    for kap in [Q(j, 1680) for j in range(840)]+[
            k+d for k in (Q(1, 4), new, full, Q(1, 3)) for d in (-eps, 0, eps)]:
        top = min(half, 1-2*kap)
        low, old = curve(kap, 7), curve(kap, 8)
        check(old <= low <= top, "ordered bounds")
        check((low > old) == (Q(1, 4) < kap < full), "strict improvement interval")
        check((low == top) == (kap == 0 or kap >= new), "exact interval from the bounds")
        gap = kap/2 if kap <= Q(1, 4) else max(0, (15-46*kap)/28)
        check(top-low == gap, "piecewise gap")
    # Check the partition on every feasible pair of small directional counts.
    for b in range(3, 30):
        for split in range(1, (b+1)//2):
            for x in range(b+1):
                for y in range(b-x+1):
                    heavy, light = max(x, y), min(x, y)
                    mod = heavy <= b-split and light <= b//2
                    ext = heavy > b-split and light <= split
                    check(mod != ext, "one stopped tree per oriented leaf")

    def dyadic(n):
        return 1 << (n.bit_length()-1)

    def widths(kap, portion, cost, size, grid):
        limit = min((1-3*kap)/2, gain(kap, cost))
        delta = portion*limit
        mu = (4*delta+(4*kap-1)/cost)/2
        s = int(size*min((1-3*kap)/2-delta, mu-4*delta, 4*kap-1-cost*mu, kap)/100)
        step = dyadic((s-1)//2) if grid else 2
        m = int(size*mu)//step*step
        k = int(size*((1-kap)/2+delta))
        n = int(size*(half-kap)-s)
        e = (2*size-s)//4
        c0, reserve = s//16, s//16
        c1 = m+2*s if cost == 7 else 2*m
        d = 2*m
        split = d+c1+2*s
        b = int(2*kap*size+Q(s, 16))
        check(s > 0 and 0 <= size*mu-m < step and m % 2 == 0, "field rounding")
        check(0 < c0 < m < c1 <= d and (c1 < d) == (cost == 7), "active prefixes")
        check(n < k-m//2 < k < 2*n and 2*split < b, "logical and tree widths")
        # Synthetic overheads for width inequalities. The tag proxy below
        # is independent of the two answer lengths in Appendix I.
        slack, h = s//256, s//1024
        a, g = dyadic(h//1024), dyadic(h//4096)
        mask = a//256
        cutoff = mask//128
        t = cutoff//65536
        tag = 2*(t//16)
        q = n+tag//2+2*t
        ell = 4*mask + 4*(a//128)+tag+2*t
        u = dyadic(t//1024)
        w, wd = size//2-2*u, e+a
        rank_slack = s//100
        check(0 < 2*t <= g < c0 and 2*h < c0//16 and 22*t+tag < h//10,
              "short labels and key allowance")
        check(2*u+h+wd < w and q+d < e and 8*ell < a, "physical storage")
        check(2*k-2*n+rank_slack+k < 2*k, "ordinary rotation")
        check(d+2*(k+1) < 2*e and
              2*(k-m//2)-2*n+rank_slack+tag+2*(k+1) < 2*e,
              "diagonal opposite word and surviving projected space")
        for cap, active, output in [(b-split, c1, 0), (b//2, d, 0),
                                    (b, c0, None), (split, d, q)]:
            j = a+q+active
            check(2*(2*u+h+j+slack)+cap+48*u < 2*w and j+slack < wd,
                  "nested outer prefix and lift")
            check(2*j+cap+reserve+h+1 < 2*wd, "primary report")
            if output is not None:
                check(2*(a+q)+active+cap+reserve+2*output+d+a+20*h+10 < 2*wd,
                      "diagonal word and long report")
        # Here t is a synthetic substitute for m_0 in B_4. The separate
        # row fixture uses a distinct m_0 and derives all four tag lengths.
        b4 = four_row_cost(m0=t, tag=tag, t=t)
        loss = b4+2*cutoff+4+2*t+1+tag+2*t
        check(b4 < cutoff and tag < t//4 and tag//2+4*t < cutoff//2,
              "synthetic four-row width inequalities")
        check(2*(2*h+2*a+4*t+2*g+1+tag+2*t) < c0-2*g, "short prefix loss")
        check(2*loss < c1-m-2*g and 2*(loss+ell) < a and loss < mask,
              "one reference, short product and mask losses")
        check(4*cost*delta*size+(2*cost-6)*s < (4*kap-1)*size,
              "eliminated leading width inequalities")

    budgets = [Q(i, 1200) for i in range(301, 400)]+[
        Q(1, 4)+eps, new-eps, new, new+eps, full-eps, full, full+eps, Q(1, 3)-eps]
    for i, kap in enumerate(budgets):
        for cost, portion, grid in product((7, 8), (half, Q(99, 100), 1-eps), (False, True)):
            widths(kap, portion, cost, pow(2, 384)+i%3-1, grid)


def row_width_test():
    """Appendix I.1 arithmetic for an exact division and a padded last chunk.

    D0 and rho are illustrative inputs. This does not construct the list
    of maps in Lemma H.3 or establish its constants.
    """
    cutoff, m0, t = pow(2, 188), pow(2, 168), pow(2, 171)
    d0, gamma, rho = Q(1, pow(2, 16)), Q(1, pow(2, 24)), Q(1, pow(2, 26))
    D0, L_star = 5, pow(2, 24)
    b2, b1 = pow(2, 116), pow(2, 52)
    r = cutoff//1000
    for n, expected_chunks in [(pow(2, 192), pow(2, 24)), (3*pow(2, 190)+1, 3*pow(2, 22)+1)]:
        n0 = 1 << (n-1).bit_length()
        check(n0//2 < n <= n0 and 0 < cutoff < n, "padded right word and cutoff")
        check(d0*n0 <= r-1 and 64*gamma*(n+n0) <= r, "row entropy reserves")
        check(pow(2, 16)*m0 <= cutoff and n0 % m0 == 0 and m0 != t,
              "independent dyadic projection width")
        check(all(v > 0 and v & (v-1) == 0 for v in (n0, m0, b1, b2, t)),
              "binary tower degrees")
        L = (n+m0-1)//m0
        tau = int(8*gamma*m0)
        check(L == expected_chunks and L <= L_star and 0 < 8*L*tau <= r,
              "chunk count and moment allowance")
        check(0 < b1 < b2 < m0 and b2 % b1 == 0, "two distinct subfield scales")
        for b in (b1, b2):
            check(m0 % b == 0 and 16*b <= min(gamma*m0, rho*m0, r),
                  "subfield divisibility and answer length")
        rows = [D0*L*b for b in (b1, b1, b2, b2)]
        check(all(h % 2 == 0 for h in rows), "Bell pairs within each row")
        check(1000*L_star*(rows[0]+rows[1]) <= b2, "first pair fits second scale")
        H = sum(rows)
        check(H == 2*D0*L*(b1+b2) and H % (1+b2//b1) == 0, "total split tag")
        check(16*(L_star+1)*H <= r and pow(2, 16)*H <= cutoff, "aggregate tag bounds")
        B4 = four_row_cost(m0, H, t)
        # Independent count using t = 8*m0 and the known number of chunks.
        check(B4 == 200*(17*m0+10*expected_chunks*(pow(2, 52)+pow(2, 116))+1),
              "four-row product expansion exponent")
        check(B4 < cutoff and 4*H < t and H+8*t < cutoff and 10000*t < cutoff,
              "tag, purity and expansion reserves")


def uniform_checks():
    cases = [
        ("nontracial side and coherent history", coeff_test),
        ("transposed Choi pullback and cover", compression_test),
        ("tree weights, local cancellation and suffix pullback", tree_test),
        ("grid intersections and multilinear coefficients", grid_test),
        ("alternating rank and marked symplectic partners", rank_test),
        ("spectra and extension examples", marginal_test),
        ("prefix lifting and controlled extras", nested_test),
        ("complementary transport with flags", complementary_test),
        ("two-variable list recovery", list_test),
        ("outer Pauli frames and reversible erasure (u=2 algebraic example)", erasure_test),
        ("label translation, polynomial binding and syndromes", data_test),
        ("purity averaging", authentication_test),
        ("identity coefficients", coefficient_projection_test),
        ("small color system", color_test),
        ("product character matrices and guessed words", product_word_test),
        ("affine fibers and rectangular squares (v=3 algebraic example)", affine_mask_test),
        ("spectral splitting, coherence and tag-dependent bin cuts", spectral_split_test),
        ("crossed adjoints with joint reference test", crossed_test),
        ("mixed difference on all matrix units", mixed_difference_test),
        ("projected Bell extension with nontrivial center", projected_reference_test),
        ("fixed tag and averaged frame copy formulas", tag_pullback_test),
        ("840 budgets, 2520 synthetic width-inequality examples (I)", rate_test),
        ("arbitrary Pauli subspaces and transvection histories", subspace_history_test),
        ("quotient fibers, signed pairings and one reference", quotient_pairing_test),
        ("corrected copy, diagonal reports and a common spectral cut", prepared_report_test),
        ("both crossings, 1284 synthetic width-inequality examples (II, m0 proxy t)", prefix_rate_test),
        ("four-row widths, subfield divisibility, both tag scales, H and B_4", row_width_test),
    ]
    for name, test in cases:
        test()
        print("PASS", name)


# Numerical checks for the quantum suffix and the carrier comparisons.
# The following small dense tensors store the last index fastest. Contraction
# labels explicitly track the order of input, output and reference indices.


def require(condition, *details):
    if not condition:
        raise AssertionError(details)


def strides(shape):
    return tuple(math.prod(shape[i+1:]) for i in range(len(shape)))


class Tensor:
    def __init__(self, shape, entries):
        self.shape = tuple(shape)
        self.data = list(entries)
        require(len(self.data) == math.prod(self.shape), self.shape, len(self.data))

    def __len__(self):
        return self.shape[0]

    def __iter__(self):
        step = math.prod(self.shape[1:])
        for start in range(0, len(self.data), step):
            if len(self.shape) == 1:
                yield self.data[start]
            else:
                yield Tensor(self.shape[1:], self.data[start:start+step])

    def _selection(self, key):
        keys = key if isinstance(key, tuple) else (key,)
        require(len(keys) <= len(self.shape))
        keys += (slice(None),) * (len(self.shape)-len(keys))
        axes, shape = [], []
        for n, k in zip(self.shape, keys):
            if isinstance(k, slice):
                indices = range(n)[k]
                shape.append(len(indices))
                axes.append(indices)
            else:
                axes.append((range(n)[k],))
        steps = strides(self.shape)
        return tuple(shape), (sum(i*s for i, s in zip(idx, steps)) for idx in product(*axes))

    def __getitem__(self, key):
        shape, indices = self._selection(key)
        if not shape:
            return self.data[next(indices)]
        return Tensor(shape, (self.data[i] for i in indices))

    def __setitem__(self, key, value):
        shape, indices = self._selection(key)
        if isinstance(value, Tensor):
            require(shape == value.shape)
            for i, z in zip(indices, value.data):
                self.data[i] = z
        else:
            for i in indices:
                self.data[i] = value

    def copy(self):
        return Tensor(self.shape, self.data)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        if -1 in shape:
            size = len(self.data) // -math.prod(shape)
            shape = tuple(size if n == -1 else n for n in shape)
        return Tensor(shape, self.data)

    def ravel(self):
        return self.reshape(-1)

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], list):
            axes = axes[0]
        require(sorted(axes) == list(range(len(self.shape))))
        shape = tuple(self.shape[i] for i in axes)
        steps = strides(self.shape)
        moves = [steps[i] for i in axes]
        return Tensor(shape, (self.data[sum(i*s for i, s in zip(idx, moves))]
                              for idx in product(*(range(n) for n in shape))))

    @property
    def T(self):
        return self.transpose(1, 0)

    def conj(self):
        return Tensor(self.shape, (z.conjugate() for z in self.data))

    def __add__(self, other):
        if isinstance(other, Tensor):
            require(self.shape == other.shape)
            return Tensor(self.shape, (x+y for x, y in zip(self.data, other.data)))
        require(other == 0)  # Initial term of sum.
        return self

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-1)*other

    def __mul__(self, scale):
        return Tensor(self.shape, (scale*z for z in self.data))

    __rmul__ = __mul__

    def __truediv__(self, scale):
        return self * (1/scale)

    def __matmul__(self, other):
        m, n = self.shape
        h, k = other.shape
        require(n == h)
        columns = [other.data[j::k] for j in range(k)]
        result = []
        for i in range(0, m*n, n):
            row = self.data[i:i+n]
            result.extend(sum(a*b for a, b in zip(row, col)) for col in columns)
        return Tensor((m, k), result)


def stack(items):
    items = list(items)
    first = items[0]
    if isinstance(first, (tuple, list)):
        return stack(map(stack, items))
    if isinstance(first, Tensor):
        require(all(x.shape == first.shape for x in items))
        return Tensor((len(items),)+first.shape, (z for x in items for z in x.data))
    return Tensor((len(items),), items)


def zeros(shape):
    return Tensor(shape, [0]*math.prod(shape))


def diagonal(values):
    n = len(values)
    out = zeros((n, n))
    out.data[::n+1] = list(values)
    return out


def identity(n):
    return diagonal([1]*n)


def dagger(x):
    return x.conj().T


def tensor_product(a, b):
    m, n = a.shape
    h, k = b.shape
    return Tensor((m*h, n*k), (x*y for i in range(m) for j in range(h)
                                for x in a.data[i*n:i*n+n] for y in b.data[j*k:j*k+k]))


def inner(x, y):
    require(x.shape == y.shape)
    return sum(a.conjugate()*b for a, b in zip(x.data, y.data))


def square(x):
    return inner(x, x).real


def frobenius(x):
    return sqrt(square(x))


def trace(x):
    n, m = x.shape
    require(n == m)
    return sum(x.data[::n+1])


def contract(formula, *tensors):
    """Sum repeated indices, using an explicit output order, e.g. iaib->ab."""
    inputs, output = formula.split('->')
    terms = list(zip(inputs.split(','), tensors))
    require(len(terms) == len(tensors) == len(inputs.split(',')))
    sizes = {}
    for labels, x in terms:
        require(len(labels) == len(x.shape))
        for label, n in zip(labels, x.shape):
            require(sizes.setdefault(label, n) == n, formula)

    def combine(left, right, keep):
        la, a = left
        lb, b = right
        summed = ''.join(dict.fromkeys(c for c in la+lb if c not in keep))
        # Repeated labels within one argument share an index (a partial trace).
        def steps(labels, shape):
            result = Counter()
            for label, step in zip(labels, strides(shape)):
                result[label] += step
            return result
        sa, sb = steps(la, a.shape), steps(lb, b.shape)

        def offsets(labels):
            pos = [(0, 0)]
            for c in labels:
                pos = [(i+k*sa[c], j+k*sb[c]) for i, j in pos for k in range(sizes[c])]
            return pos
        sums = offsets(summed)
        av, bv = a.data, b.data
        return Tensor((sizes[c] for c in keep),
                      (sum(av[i+u]*bv[j+v] for u, v in sums) for i, j in offsets(keep)))

    if len(terms) == 1:
        terms.append(('', Tensor((), [1])))
    while len(terms) > 2:
        choices = []
        for i in range(len(terms)):
            for j in range(i):
                labels = terms[i][0] + terms[j][0]
                needed = output + ''.join(t[0] for k, t in enumerate(terms) if k not in (i, j))
                keep = ''.join(dict.fromkeys(c for c in labels if c in needed))
                cost = math.prod(sizes[c] for c in set(labels))
                choices.append((cost, len(keep), i, j, keep))
        _, _, i, j, keep = min(choices)
        terms.append((keep, combine(terms.pop(i), terms.pop(j), keep)))
    result = combine(terms[0], terms[1], output)
    return result if output else result.data[0]


def same(x, y):
    if isinstance(x, Tensor):
        require(x.shape == y.shape, x.shape, y.shape)
        for a, b in zip(x.data, y.data):
            same(a, b)
    else:
        require(abs(x-y) <= TOL*(1+abs(y)), x, y)


def le(x, y):
    require(x <= y + TOL*max(1, abs(y)), x, y)


def gaussian(*shape):
    return Tensor(shape, (complex(rng.gauss(0, 1), rng.gauss(0, 1))/sqrt(2)
                          for _ in range(math.prod(shape))))


def vec(*shape):
    a = gaussian(*shape)
    return a / frobenius(a)


def iso(rows, cols):
    """Orthonormal columns (or rows) by twice-reorthogonalized Gram-Schmidt."""
    if rows < cols:
        return dagger(iso(cols, rows))
    basis = []
    for _ in range(cols):
        x = gaussian(rows)
        for _ in range(2):
            for y in basis:
                x = x - inner(y, x)*y
        basis.append(x/frobenius(x))
    result = stack(basis).T
    same(dagger(result) @ result, identity(cols))
    return result


def hermitian_eigen(matrix, vectors=True):
    """Cyclic complex Jacobi rotations. Eigenvectors, when requested, are columns."""
    n, m = matrix.shape
    require(n == m)
    a = [list(row) for row in matrix]
    v = [list(row) for row in identity(n)] if vectors else None
    threshold = 2e-15*max(1, frobenius(matrix))
    for _ in range(80):
        changed = False
        for p in range(n):
            for q in range(p+1, n):
                b = a[p][q]
                r = abs(b)
                if r <= threshold:
                    continue
                changed = True
                tau = (a[q][q].real - a[p][p].real)/(2*r)
                t = math.copysign(1, tau)/(abs(tau)+math.hypot(1, tau))
                c = 1/math.hypot(1, t)
                s = c*t*b/r
                sc = s.conjugate()
                a[p][p] = a[p][p].real - t*r
                a[q][q] = a[q][q].real + t*r
                a[p][q] = a[q][p] = 0
                for k, row in enumerate(a):
                    if k != p and k != q:
                        x, y = row[p], row[q]
                        row[p], row[q] = c*x-sc*y, s*x+c*y
                        a[p][k], a[q][k] = row[p].conjugate(), row[q].conjugate()
                if vectors:
                    for row in v:
                        x, y = row[p], row[q]
                        row[p], row[q] = c*x-sc*y, s*x+c*y
        if not changed:
            values = [a[i][i].real for i in range(n)]
            if not vectors:
                return values
            basis = stack(v)
            same(basis @ diagonal(values) @ dagger(basis), matrix)
            return values, basis
    raise ArithmeticError("Jacobi iteration did not converge")


def eigenvalues(matrix):
    return hermitian_eigen(matrix, False)


def spectrum(matrix, transform):
    same(matrix, dagger(matrix))
    values, basis = hermitian_eigen(matrix)
    return basis @ diagonal([transform(x) for x in values]) @ dagger(basis)


def singular_values(x):
    if x.shape[0] == x.shape[1] and frobenius(x-dagger(x)) < 1e-12:
        return [abs(e) for e in eigenvalues(x)]
    if x.shape[0] < x.shape[1]:
        x = dagger(x)
    return [sqrt(max(0, e)) for e in eigenvalues(dagger(x) @ x)]


def op(x):
    return max(singular_values(x))


def nuclear(x):
    return sum(singular_values(x))


def eliminate(matrix, tol=1e-10):
    """Row reduction with pivoting for rank and a homogeneous null vector."""
    a = [list(row) for row in matrix]
    m, n = matrix.shape
    pivots = []
    for col in range(n):
        i = len(pivots)
        if i == m:
            break
        j = max(range(i, m), key=lambda k: abs(a[k][col]))
        if abs(a[j][col]) <= tol:
            continue
        a[i], a[j] = a[j], a[i]
        a[i] = [x/a[i][col] for x in a[i]]
        for k in range(m):
            if k != i:
                a[k] = [x-a[k][col]*y for x, y in zip(a[k], a[i])]
        pivots.append(col)
    v = [0]*n
    if len(pivots) < n:
        j = next(k for k in range(n) if k not in pivots)
        v[j] = 1
        for i, col in enumerate(pivots):
            v[col] = -a[i][j]
    return len(pivots), stack(v)


def clock_and_shift(d):
    shift = stack([identity(d)[i-1] for i in range(d)])
    phase = diagonal([cmath.exp(2j*math.pi*i/d) for i in range(d)])
    return shift, phase


def powers(x):
    a = identity(len(x))
    for _ in range(len(x)):
        yield a
        a = a @ x


def upper(kap):
    return min(Q(1, 2), 1-2*kap)


def existential_rate(kap):
    return min(1-2*kap, Q(1,2)-2*kap/5)


def strict_design(N, kap, rate, nu, all_groups=False):
    # Greek nu denotes the bare fraction. The tiny widths below test
    # arithmetic only and do not stand for actual sampler exponents.
    gap = min(1-2*kap-rate, nu-rate/2, nu-2*rate+Q(1, 2), rate-nu,
              Q(1,2)-kap/2-nu, Q(3,4)-kap-rate/2-nu, nu-Q(1, 2)+kap, kap)
    S = int(N*gap/100)
    require(S > pow(2, 100))
    k, n, e, b = int(N*rate), int(N*nu), N//2-S, int(N*2*kap)+S
    h, lam, eps = S//(pow(2, 14)), S//256, S//256
    a = 1 << (h.bit_length()-16)
    v = a//256
    cut = v//256
    t = cut//(pow(2, 16))
    H = 2*(t//128)
    u = 1 << (H.bit_length()-10)
    w, wd, q = N//2-2*u, e+a, n+H//2+2*t
    require(2*u+h+wd < w and H//2+4*t < cut//2 and u > 1)
    require(n < k < 2*n and 2*k < n+e and b >= 2*kap*N)
    prefix = (k-n+min(n, e-k-1))//2
    require(k-n < prefix < min(n, e-k-1))
    require(q-prefix+1 < 2*n-k)
    # Every affine piece of the suffix rounding is covered at the boundaries and
    # their neighbours. Also enumerate entire sets for interior choices.
    end = (b//2)//S
    pivots = [0, end, (2*n+b-2*e+8*S)//S, (2*e-4*n-8*S)//S-1]
    tests = sorted({j+i for j in pivots for i in range(-4, 5) if 0 <= j+i <= end})
    if all_groups:
        tests = range(end+1)
    smallest = N
    for j in tests:
        ca, cb = b-j*S, min(b//2, (j+1)*S)
        require(ca+cb <= b+S and cb >= j*S)
        s = max(0, n+(ca+1)//2-e+4*S)
        r = max(0, 2*n+(cb+1)//2-e+4*S) if s else q
        require(0 <= s < q and 0 <= r <= q)
        if s:
            margin = 2*n-k-2*s-r
            require(margin >= 70*S, kap, j, margin, S)
            smallest = min(smallest, margin)
        for cap, skip, o in ((ca, s, 0), (cb, 0, q-r)):
            active = a+q-skip
            require(2*(2*u+h+active+eps)+cap+48*u < 2*w)
            require(active+eps < wd and 2*active+cap+lam+h+1 < 2*wd)
            require(2*active+cap+lam+2*o+2*a+20*h+10 < 2*wd)
    require(smallest < N)
    return len(tests)


def test_designs():
    # Check the two coding bounds on the same grid, including both crossings.
    # The intermediate carrier test is a different optimization.
    for j in range(368):
        kap = Q(j, 736)
        uniform = min(1-2*kap, (1-kap)/2 + max(4*kap-1, Q(0))/28)
        existential = existential_rate(kap)
        require(uniform <= existential <= upper(kap))
        require((uniform == upper(kap)) == (not kap or kap >= Q(15, 46)))
        require((existential == upper(kap)) == (not kap or kap >= Q(5, 16)))
        gap = 2*kap/5 if kap <= Q(1, 4) else max(Q(0), Q(1, 2)-8*kap/5)
        require(upper(kap)-existential == gap)
    require(Q(15, 46)-Q(5, 16) == Q(5, 368))
    require(existential_rate(Q(1, 4)) == Q(2, 5) == Q(3, 8)+Q(1, 40))
    require(existential_rate(Q(5, 16)) == Q(3, 8))
    require(existential_rate(Q(1, 5)) == Q(21, 50))
    require(Q(13, 40)-Q(5, 16) == Q(1, 80))
    total = strict_design(pow(2, 206)+37, Q(1, 4), Q(399, 1000), Q(299, 1000), True)
    for j in range(300):
        kap = Q(j+1, 903)
        lim, base = existential_rate(kap), (1-kap)/2
        require(base < lim <= upper(kap))
        require((lim == upper(kap)) == (kap >= Q(5, 16)))
        for frac in (Q(1, 2), Q(99, 100), Q(99999, 100000)):
            rate = base+frac*(lim-base)
            lo = max(2*rate-Q(1, 2), rate/2)
            hi = min(rate, Q(1, 2)-kap/2,Q(3,4)-kap-rate/2)
            require(lo < hi)
            total += strict_design(pow(2, 206)+3*j, kap, rate, (lo+hi)/2)
    for b in range(1, 62):
        for step in range(1, b+2):
            for bb in range(b//2+1):
                j = bb//step
                ca, cb = b-j*step, min(b//2, (j+1)*step)
                require(b-bb <= ca and bb <= cb and ca+cb <= b+step)
    return f"901 exact designs, {total} rounded lists, small path partitions"


def test_suffix():
    # Bell insertion, unfolding and the split with a free input copy.
    largest = 0
    for c, s, env, ret in [(3, 2, 3, 3), (2, 4, 3, 2), (2, 2, 4, 1)]:
        # s here is the dimension, c is remaining work.
        original = iso(ret*env*s, c).reshape(ret, env, s, c)
        wide = math.sqrt(s)*original.reshape(ret*env, s*c)
        inserted = wide.reshape(ret, env, s, c)/math.sqrt(s)
        same(inserted, original)
        le(op(wide), s)
        gram = (dagger(wide) @ wide).reshape(s, c, s, c)
        same(contract("iaib->ab", gram)/s, identity(c))
        W = inserted.reshape(ret*env*s, c)
        M = contract("reifj->eifj", contract(
            "reia,rfja->reifj", inserted, inserted.conj())).reshape(env*s, env*s)
        threshold = ret/8
        P = spectrum(M, lambda x: float(x > threshold))
        same(P@P, P)
        high = (tensor_product(identity(ret), P) @ W).reshape(ret, env, s, c)
        low = inserted-high
        low_m = contract("reia,rfja->eifj", low, low.conj()).reshape(env*s, env*s)
        le(op(low_m), threshold)
        terminal = math.sqrt(s)*P.reshape(env, -1)
        le(pow(op(terminal), 2), 8*pow(op(wide), 2))
        # P acts on the prepared environment and copy, leaving the
        # prepared return alone. The same q input is then plugged in.
        state = vec(s, c)
        out1 = math.sqrt(s)*contract("reia,ia->re", high, state)
        out2 = contract("eifj,rfja,ia->re", terminal.reshape(env,s,env,s), high, state)
        same(out1, out2)
        largest = max(largest, op(wide))
    # Sharp norm example. An isometry moves the work index into the copy.
    for s in [2, 4, 8]:
        wide = math.sqrt(s)*identity(s).reshape(1, s*s)
        same(op(wide), s)
        same(contract("iaib->ab", (dagger(wide)@wide).reshape(s,s,s,s))/s, identity(s))
    return f"Bell unfolding, spectral reproduction, sharp norm (sample maximum {largest:.3f})"


def test_four_moment():
    # X and Y are standard Gaussians, the two opposite list sizes are p and Q.
    for d, p, Q, G in [(2,1,2,2), (2,2,4,1), (3,2,3,3), (3,1,4,2)]:
        D = d*d
        X, Y = gaussian(G,p,d,d), gaussian(G,Q,d,d)
        xmean = p*contract("lm,ac,be->lmacbe", identity(G),identity(d),identity(d))
        ymean = (Q/p)*xmean
        xprod = contract("liab,mice->lmacbe", X.conj(), X)
        yprod = contract("ljab,mjce->lmacbe", Y, Y.conj())

        def realign(x, y):
            return contract("lmacbe,lmrstu->arcsbteu", x, y).reshape(D*D,D*D)
        # a=(a,r), c=(c,s), b=(b,t), e=(e,u)
        M = contract("liab,ljrt->ijarbt", X,Y.conj()).reshape(p,Q,D,D)
        N = contract("ijab,ijce->acbe", M.conj(), M).reshape(D*D,D*D)
        same(N, realign(xprod, yprod))
        N0 = realign(xprod-xmean, yprod-ymean)
        pos1 = realign(xprod, ymean)
        pos2 = realign(xmean, yprod)
        diag = realign(xmean, ymean)
        same(N, N0+pos1+pos2-diag)

        # Realignment is a pairing of two *ordered* lists of operators.
        A = gaussian(D,3,2)/d
        B = gaussian(D,4,2)/d
        psi = vec(2,2)
        V = contract("aik,bjl,kl->abij", A,B,psi)
        left = contract("cik,aiu,uv->ackv", A.conj(), A,psi).reshape(D*D,-1)
        right = contract("bjl,ejv,uv->beul", B.conj(),B,psi).reshape(D*D,-1)

        def apply(n):
            return inner(left,n@right)
        raw = contract("ijab,abkl->ijkl", M,V)
        same(pow(frobenius(raw), 2), apply(N))
        le(abs(apply(N0)), op(N0)*frobenius(left)*frobenius(right))
        W = V.reshape(d,d,d,d,3,4)
        first = Q*pow(frobenius(contract("liab,arbtuv->lirtuv",X,W)), 2)
        second = p*pow(frobenius(contract("ljrt,arbtuv->ljabuv",Y.conj(),W)), 2)
        same(first, apply(pos1))
        same(second, apply(pos2))
        same(apply(diag), G*p*Q*pow(frobenius(V), 2))
        le(first, Q*pow(op(X.reshape(G*p,D)), 2)*pow(frobenius(V), 2))
        le(second, p*pow(op(Y.reshape(G*Q,D)), 2)*pow(frobenius(V), 2))
        le(apply(N).real, abs(apply(N0))+first+second)
    return "fourth-moment reshuffle, Gram lists and both positive covariance terms"


def test_flattenings():
    # Deterministic coefficient array for the four independent families.
    # Separate Kronecker factors avoid materializing a huge dense array.
    for d in (2,3):
        eye = identity(d)
        elementary = contract("ac,bd->abcd",eye,eye)
        for append_rows in [True,False]:
            flat = (elementary.transpose(0,2,3,1).reshape(pow(d, 3),d) if append_rows
                    else elementary.reshape(d,pow(d, 3)))
            same(op(flat), math.sqrt(d))
    for dims in [(2,3,2,2), (1,2,3,2)]:
        p,Q,g,h = dims
        edges = [(0,1,p),(2,3,Q),(0,2,g),(1,3,h)]
        # Keep an explicit small tensor of all four matched labels.
        sizes = [p*g,p*h,Q*g,Q*h]
        tensor = zeros(sizes)
        for i,j,l,m in product(range(p),range(Q),range(g),range(h)):
            tensor[i*g+l,i*h+m,j*g+l,j*h+m] = 1
        for sides in product([0,1],repeat=4):
            order = sorted(range(4), key=sides.__getitem__)
            rows = math.prod(sizes[i] for i in order if not sides[i])
            mat = tensor.transpose(order).reshape(rows,-1)
            predicted = math.prod(math.sqrt(size) for i,j,size in edges if sides[i]==sides[j])
            same(op(mat), predicted)
            le(op(mat), math.sqrt(p*Q*g*h))
    return "all 16 Gaussian row/column assignments for two matched-index tensors"


def test_prepared_pairing():
    # Both priors have prepared A and B prefix ports. The residual B
    # output is live on both arms. The reference bands need not agree.
    for d,p,Q,g,r in [(2,1,2,2,2), (3,2,3,1,2), (3,2,2,2,3)]:
        o = 2
        pa = vec(o,o,2,2)
        pk = vec(o,o,2,2)
        SA = gaussian(3,d,2)/d
        FA = gaussian(3,d,2)/d
        SB = gaussian(r,4,d,2)/(d*r)
        FB = gaussian(r,4,d,2)/(d*r)
        X = gaussian(g,p,d,d)/d
        Y = gaussian(g,Q,d,d)/d
        J = iso(p*o*o*r, Q*o*o*r).reshape(p,o,o,r,Q,o,o,r)
        # Direct contraction in circuit order at a single residual label.
        bra = contract("uvhk,eah,zfbk,liab->liuvzef",pa,SA,SB,X.conj())
        ket = contract("uvhk,eah,zfbk,ljab->ljuvzef",pk,FA,FB,Y.conj())
        out = contract("iuvzjstw,ljstwef->liuvzef",J,ket)
        A = contract("eah,ecm->achm",SA.conj(),FA)
        M = contract("liab,ljce->ijacbe",X,Y.conj())
        total = 0j
        for z in range(r):
            B = contract("fbk,wfen->bekwn",SB[z].conj(),FB)
            # Prefix ports and both incoming work spaces remain present.
            lhs = contract("iuvjstw,uvhk->ijstwhk",J[:,:,:,z].conj(),pa)
            rhs = contract("ijacbe,achm,bekwn,stmn->ijstwhk",M,A,B,pk)
            le(pow(frobenius(lhs), 2), p)
            pair = inner(lhs,rhs)
            same(pair,inner(bra[:,:,:,:,z],out[:,:,:,:,z]))
            le(pow(abs(pair), 2)/(p*Q),pow(frobenius(rhs), 2)/Q)
            total += pair
        same(total, inner(bra,out))
        # The summed coefficient bounds use one inserted norm per arm.
        for S, Fop in [(SA,FA),(SB[0],FB.transpose(1,0,2,3))]:
            St = S.reshape(S.shape[0],-1)
            Ft = Fop.reshape(-1,d*2)
            ins = lambda mat: op(contract("iaib->ab",
                            (dagger(mat)@mat).reshape(d,2,d,2))/d)
            limit = d*pow(max(op(St),op(Ft)), 2)*max(ins(St),ins(Ft))
            if len(Fop.shape) == 3:
                blocks = contract("eah,ecm->achm",S.conj(),Fop)
            else:
                blocks = contract("eah,ewcm->acwhm",S.conj(),Fop)
            blocks = blocks.reshape(d*d,-1,2)
            X1 = sum(dagger(v)@v for v in blocks)
            X2 = sum(v@dagger(v) for v in blocks)
            le(op(X1),limit)
            le(op(X2),limit)
    # The mask pairing moves only the B terminal. Its first return is
    # already prepared on both arms and its second only on the bra.
    # Use a live A return, full data-reference entanglement, and
    # two different work priors. Compare the conjugated block form.
    for d in [2,3]:
        psi = vec(d,d,d)
        zeta, xi = vec(2,2,2,2), vec(2,2,2)
        Gop, Fop = gaussian(3,2,d,2), gaussian(3,2,d,2)
        S, H = gaussian(4,d,2), gaussian(4,2,d,2)
        J = iso(8*d,8*d).reshape(2,2,2,d,2,2,2,d)
        C = contract("zbk,zvdl->bkvdl",S.conj(),H)
        pulled = contract("uiwrxjvt,euah,iwhk,abr->xjvtebk",
                            J.conj(),Gop,zeta,psi)
        for mask in (identity(d),iso(d,d)):
            masked = contract("bc,acr->abr",mask,psi)
            bra = contract("euah,zbk,iwhk,abr->uiwrez",Gop,S,zeta,masked)
            ket = contract("excm,zvdl,jml,cdt->xjvtez",Fop,H,xi,masked)
            actual = inner(bra,contract("uiwrxjvt,xjvtez->uiwrez",J,ket))
            conjC = contract("ab,akvcl,cd->bkvdl",mask.conj(),C,mask)
            restored = contract("excm,bkvdl,jml,cdt->xjvtebk",
                                  Fop,conjC,xi,psi)
            same(actual,inner(pulled,restored))
    return "unequal reference bands, residual components and the B-only adjoint"


def test_residual_split():
    seen = 0
    for d,f,bwork,env,ket_out in [(3,2,3,4,3),(4,3,4,6,2),(3,4,4,5,2),(5,2,2,6,2)]:
        ket_work=2
        for _ in range(6):
            S = iso(f*env,d*bwork).reshape(f,env,d,bwork)
            Fop = iso(env*ket_out,d*ket_work).reshape(env,ket_out,d,ket_work)
            W = S.reshape(f,env*d,bwork)/math.sqrt(d)
            M = sum(w@dagger(w) for w in W)
            P = spectrum(M,lambda u: float(u > 1/f))
            L = identity(d*env)-P
            U = math.sqrt(d)*stack([P@w for w in W]).reshape(S.shape)
            T = math.sqrt(d)*stack([L@w for w in W]).reshape(S.shape)
            same(U+T,S)
            seen += int(frobenius(U)>1e-6 and frobenius(T)>1e-6)
            left = sum(t.reshape(env,-1)@dagger(t.reshape(env,-1)) for t in T)
            same(left,d*contract("aibi->ab",(L@M@L).reshape(env,d,env,d)))
            le(op(left),f)
            # Horizontal rows Z_u and identity on the free output.
            Zs = [T[:,:,i,:].transpose(1,0,2).reshape(env,-1) for i in range(d)]
            gram = sum(dagger(Z)@Z for Z in Zs)
            joined = stack([L@w for w in W]).transpose(1,0,2).reshape(env*d,-1)
            same(gram,d*dagger(joined)@joined)
            same(op(gram),d*op(L@M@L))
            D = contract("ieua,eovb->uviaob",T.conj(),Fop).reshape(d*d,-1,ket_work)
            col = sum(dagger(x)@x for x in D)
            row = sum(x@dagger(x) for x in D)
            bound = tensor_product(gram,identity(ket_out))
            le(0,min(eigenvalues(bound-row)))
            le(op(col),d*f)
            le(op(row),d/f)
            le(f*math.sqrt(op(col)*op(row)),d*f)
            # Reproduce the high amplitude through an inserted projection.
            term = math.sqrt(d)*P.reshape(env,d,-1)
            reconstructed = contract("euc,icb->ieub",term,stack([P@w for w in W]))
            same(reconstructed,U)
            le(op(term.reshape(env,-1)),f)
            high = contract("eua,eovb->uvaob",term.conj(),Fop).reshape(d*d,-1,ket_work)
            hcol, hrow = sum(dagger(x)@x for x in high),sum(x@dagger(x) for x in high)
            le(op(hcol),d*f*f)
            le(op(hrow),d)
            le(math.sqrt(op(hcol)*op(hrow)),d*f)
    require(seen >= 12)
    # Pass an f-dimensional input subsystem directly to the observer.
    # Use the exact equality branch of the cutoff, avoiding eigensolver
    # roundoff there. The spectator subsystem stays in the environment.
    for f,c in [(2,1),(2,3),(3,2),(4,2)]:
        d=f*c
        T=identity(d).reshape(f,c,d)
        Fop=T.transpose(1,0,2)
        W=T.reshape(f,c*d)/math.sqrt(d)
        same(W@dagger(W),identity(f)/f)
        D=contract("ieu,ezv->uviz",T,Fop).reshape(d*d,f*f,1)
        u=op(sum(dagger(x)@x for x in D))
        v=op(sum(x@dagger(x) for x in D))
        same(u,d*f)
        same(v,d/f)
        same(f*math.sqrt(u*v),d*f)
    # Rational exponent identities in the restored bound.
    for s,r in product(range(8),range(9)):
        g = 2*s+r+1
        require(max(2*s+r-g,s+r-g,2*s-g)<0)
    return f"partial return, {seen} simultaneous nonzero high/low splits, 4 equality examples"


def test_channorm():
    # Rectangular logical list, channel cover and matrix-weighted Choi estimate.
    for d, p, Q, g, f in [(2,1,2,2,2), (3,2,4,2,3), (3,1,3,3,2)]:
        X,Y = gaussian(d*g,d,p), gaussian(d*g,d,Q)
        M = contract("lai,lbj->abij",X,Y.conj())/(d*d*g)
        mat = M.reshape(d*d,p*Q)
        normM = op(mat)
        same(mat, sum(tensor_product(x,y.conj()) for x,y in zip(X,Y))/(d*d*g))
        src = M.transpose(0,2,1,3).reshape(d*p,d*Q)/math.sqrt(p*Q)
        le(nuclear(src),math.sqrt(d*p)*normM)
        C = iso(f*(f+1),d).reshape(f,f+1,d)
        B = contract("zea,web->azbw",C,C.conj()).reshape(d*f,d*f)
        same(contract("azbz->ab",B.reshape(d,f,d,f)),identity(d))
        sigma = contract("azaw->zw",B.reshape(d,f,d,f))/d
        weight = tensor_product(identity(d),spectrum(sigma,lambda x:pow(x, -.5)))
        h2 = op(weight@B@weight)
        le(trace(B@weight@weight@B).real,d*h2)
        after = contract("abij,azbw->ziwj",M,B.reshape(d,f,d,f))
        val = nuclear(after.reshape(p*f,Q*f))/math.sqrt(p*Q)
        le(val, nuclear(src))
        le(val, math.sqrt(h2*d/Q)*normM)
        # Perturb and restore the copy marginal. The perturbed branch
        # need not be a trace-preserving channel, and has some mass above trace.
        F0 = diagonal([.91+.21*i/(d-1) for i in range(d)])
        J0 = tensor_product(F0,identity(f))@(B/d)@tensor_product(F0,identity(f))
        marg = contract("azbz->ab",J0.reshape(d,f,d,f))
        filter0 = spectrum(marg,lambda x:min(1, pow(d*x, -.5)))
        filt = tensor_product(filter0,identity(f))
        J1 = filt@J0@filt
        rem = identity(d)/d - filter0@marg@filter0
        le(0,min(eigenvalues(rem)))
        J2 = J1+tensor_product(rem,sigma)
        le(op(weight@J2@weight),op(weight@J0@weight)+1/d)
        same(contract("azbz->ab",J2.reshape(d,f,d,f)),identity(d)/d)
        loss = trace(J0-J1).real
        same(loss, sum(max(0, x-1/d) for x in eigenvalues(marg)))
        le(nuclear(J0-J1),2*math.sqrt(loss*trace(J0).real))
    return "weighted compression, tracial Choi repair and rectangular reference factors"


def multiply(x,y,poly=0b10011,size=16):
    z = 0
    while y:
        if y&1:
            z ^= x
        y >>= 1
        x <<= 1
        if x&size:
            x ^= poly
    return z


def test_offsets():
    for size, poly in [(4,7),(16,19)]:
        table = [[multiply(x,y,poly,size) for y in range(size)] for x in range(size)]
        require(all(len(set(row))==size for row in table[1:]))
        for a in range(1,size):
            labels = {(table[a][x]^table[table[a][a]][y],y)
                      for x,y in product(range(size),repeat=2)}
            require(len(labels)==size*size)
        for x,y in product(range(size),repeat=2):
            if x or y:
                atoms = [table[a][x]^table[table[a][a]][y] for a in [1]+list(range(1,size))]
                require(max(atoms.count(z) for z in set(atoms))<=4)
        for mask in range(1,size):
            signs = stack([[pow(-1, bin(a&mask).count("1")) for a in row] for row in table])
            same(signs@signs.T, size*identity(size))
        C = gaussian(size,3,2)
        C /= max(map(op,C))
        Cs = contract("xy,yij->xij",signs,C)/size
        same(sum(dagger(x)@x for x in Cs),sum(dagger(x)@x for x in C)/size)
        # Use an A column whose inserted norm is one and ordinary norm d.
        d=3
        row = math.sqrt(d)*identity(d).reshape(1,d*d)
        A = [row@tensor_product(iso(d,d),identity(d)) for _ in range(size)]
        psi = vec(d,2)
        def inserted_pair(x,B):
            out = contract("ij,jk,lk->il",A[x].reshape(d,d),psi,B)
            return pow(frobenius(out), 2)/d
        le(sum(inserted_pair(x,c) for x,c in enumerate(Cs))/size,1/size)
    return "two independent purity offsets, displacement atoms and Walsh square with unfolded A"


def test_twirl():
    # A phase on the mask seed can be retained in both averages.
    paulis = [identity(2),stack([[0,1],[1,0]]),diagonal([1,-1]),
              stack([[0,-1j],[1j,0]])]
    C = gaussian(6,4)
    weights = stack([3.,2.,2.,1.])/8
    for signs in [[1,1,1,1],[1,1,-1,-1]]:
        bits=[x*s for x,s in zip(weights,signs)]
        def rotate(a,p):
            return tensor_product(dagger(p),identity(3))@a@tensor_product(p,identity(2))
        full = sum(rotate(C,p) for p in paulis)/4
        Ct = sum(w*rotate(C,p) for w,p in zip(bits,paulis))-sum(bits)*full
        bias = max(abs(sum(w*trace(dagger(q)@dagger(p)@q@p).real/2
                           for w,p in zip(bits,paulis))) for q in paulis[1:])
        cap = lambda v: contract("iaib->ab",(dagger(v)@v).reshape(2,2,2,2))/2
        le(0,min(eigenvalues(pow(bias, 2)*cap(C)-cap(Ct))))
    # The four terms need the same tuple law. Test cancellation with
    # an entangled reference after twirling either quantum site.
    st = vec(12)
    rho = contract("i,j->ij",st,st.conj())
    def dep(a,site):
        total = a*0
        for p in paulis:
            u = tensor_product(tensor_product(p,identity(2)) if site==0 else tensor_product(identity(2),p),identity(3))
            total += u@a@dagger(u)/4
        return total
    diff = rho-dep(rho,0)-dep(rho,1)+dep(dep(rho,0),1)
    same(dep(diff,0),zeros(diff.shape))
    same(dep(diff,1),zeros(diff.shape))
    return "signed rectangular Pauli estimate and both mixed cancellations on a reference"


def coefficients(w, v):
    # w[u,h,b], v[v,h,e] with h in a common environment
    return contract("uhb,vhe->uvbe", w.conj(), v)


def output_gram(w):
    rows = w.reshape(len(w), -1)
    return rows.conj() @ rows.T


def test_coefficient_norms():
    seen = 0
    for d, f, env in [(2, 2, 3), (3, 2, 3), (6, 4, 5), (8, 5, 4)]:
        for _ in range(5):
            def bands():
                w = iso(f * env, d).reshape(f, env, d)
                vals, basis = hermitian_eigen(output_gram(w))
                w = contract("ui,uhb->ihb", basis, w)
                same(output_gram(w), diagonal(vals))
                h = 1
                pieces = []
                while True:
                    keep = [i for i, x in enumerate(vals)
                            if x <= h+1e-10 and (h == 1 or x > h/2+1e-10)]
                    if keep:
                        part = stack(w[i] for i in keep)
                        le(op(output_gram(part)), h)
                        le(len(part) * h, 2 * d)
                        pieces.append((part, h, stack(basis[:, i] for i in keep).T))
                    if h >= d:
                        return pieces
                    h *= 2
            bw, bv = bands(), bands()
            whole_w, whole_v = (sum(contract("ui,ihb->uhb", b.conj(), p)
                                    for p, _, b in band) for band in (bw, bv))
            summed = zeros((f, f, d, d))
            for (w, h1, uw), (v, h2, uv) in product(bw, bv):
                c = coefficients(w, v)
                summed += contract("ui,vj,ijbe->uvbe", uw, uv.conj(), c)
                le(square(c), d * f)
                le(pow(op(c.reshape(-1, d*d)), 2), min(h1, h2))
                le(pow(op(c.reshape(-1, d)), 2), f)
                le(pow(op(c.transpose(0,1,3,2).reshape(-1, d)), 2), f)
                seen += int(h1 != h2)
            same(summed, coefficients(whole_w, whole_v))
    require(seen > 0)
    return f"three coefficient arrangements, {seen} unequal spectral-band pairs"


def test_four_arrangements():
    # Build the entire coefficient tensor. No simulated Gaussian tail is used.
    checked = 0
    for d, f1, f2, p, q, g in [(2, 1, 2, 1, 3, 2), (2, 2, 2, 2, 2, 1),
                                (3, 2, 1, 1, 2, 1)]:
        w = iso(3*f1, d).reshape(f1, 3, d)
        v = iso(3*f2, d).reshape(f2, 3, d)
        c = coefficients(w, v)
        shape = (p*q*f1*f2, d*d, g*p*d*d, g*q*d*d)
        tensor = zeros(shape)
        for i, j, a, a2, b, e, l in product(range(p), range(q), *[range(d)]*4, range(g)):
            r0 = (i*q+j)*f1*f2
            x = ((l*p+i)*d+a)*d+b
            y = ((l*q+j)*d+a2)*d+e
            tensor[r0:r0+f1*f2, a*d+a2, x, y] = c[:, :, b, e].ravel()
        x = gaussian(g, p, d, d)
        y = gaussian(g, q, d, d)
        test = contract("uvxy,x,y->uv", tensor, x.ravel(), y.conj().ravel())
        m = contract("liab,ljce->ijacbe", x, y.conj())
        r = contract("ijacbe,uvbe->ijuvac", m, c).reshape(shape[0], shape[1])
        same(test, r)
        predictions = {
            (0, 0): sqrt(p*q*g*square(c)),
            (1, 1): d*sqrt(g)*op(c.reshape(-1, d*d)),
            (0, 1): sqrt(p*d)*op(c.reshape(-1, d)),
            (1, 0): sqrt(q*d)*op(c.transpose(0,1,3,2).reshape(-1, d)),
        }
        for sides, prediction in predictions.items():
            rows = [0] + [i+2 for i, side in enumerate(sides) if not side]
            cols = [1] + [i+2 for i, side in enumerate(sides) if side]
            arr = tensor.transpose(rows+cols).reshape(int(math.prod([shape[i] for i in rows])), -1)
            same(op(arr), prediction)
            checked += 1
    return f"{checked} tensor flattenings compared to predicted norms"


def first_terminal(d, work, env):
    a = gaussian(env, d, work)
    inserted = op(contract("hai,haj->ij", a.conj(), a)/d)
    return a / sqrt(inserted)


def test_program_pairing():
    seen = 0
    for d, f, p, q, g, t in [(2, 2, 1, 3, 2, 1), (3, 2, 2, 3, 2, 3), (3, 3, 1, 2, 3, 2)]:
        h, m, o, env = 4, 2, 2, 5
        sa, fa = first_terminal(d, m, h), first_terminal(d, m, h)
        big_l = max(op(sa.reshape(h, -1)), op(fa.reshape(h, -1)))
        a = contract("ham,hcn->acmn", sa.conj(), fa)
        for gram in (contract("acmn,acms->ns", a.conj(), a),
                     contract("acmn,acsn->ms", a, a.conj())):
            le(op(gram), d*pow(big_l, 2))
        w = iso(f*env, d*t).reshape(f, env, d, t)
        v = iso(f*env, d*t).reshape(f, env, d, t)
        eta, xi = vec(o, m, t), vec(o, m, t)
        jmat = iso(o*f*p, o*f*q).reshape(o, f, p, o, f, q)
        x, y = gaussian(g, p, d, d), gaussian(g, q, d, d)
        mat = contract("liab,ljce->ijacbe", x, y.conj())
        # Direct pairing, with the private environmental indices matched last.
        bra = contract("omt,ham,ukbt,liab->liouhk", eta, sa, w, x.conj())
        ket = contract("rns,hcn,vkes,ljce->ljrvhk", xi, fa, v, y.conj())
        actual = inner(bra, contract("ouirvj,ljrvhk->liouhk", jmat, ket))
        alist = contract("acmn,rns->acrms", a, xi)
        blist = contract("vkes,ouirvj,ukbt,omt->beijrms",
                          v.conj(), jmat.conj(), w, eta)
        small = contract("ijacbe,acrms,beijrms->", mat, alist, blist.conj())
        same(small, actual)
        le(square(alist), d*pow(big_l, 2))
        le(square(blist), d*p)
        # Resolve the program on the two arms independently.
        big = 0j
        for b, e in product(range(t), repeat=2):
            c = coefficients(w[:, :, :, b], v[:, :, :, e])
            restored = contract("ijacbe,uvbe->ijuvac", mat, c)
            right = contract("ijuvac,acrm->ijuvrm", restored, alist[:, :, :, :, e])
            left = contract("ouirvj,om->ijuvrm", jmat.conj(), eta[:, :, b])
            le(square(left), p*f*square(eta[:, :, b]))
            val = inner(left, right)
            le(abs(val), sqrt(d*p*f)*big_l*op(restored.reshape(-1, d*d))
               *frobenius(eta[:, :, b])*frobenius(xi[:, :, e]))
            big += val
            seen += 1
        same(big, actual)
        le(sum(frobenius(eta[:, :, j])*frobenius(xi[:, :, i])
               for i, j in product(range(t), repeat=2)), t)
    return f"two list pairings, unequal references, {seen} crossed program blocks"


def test_extreme():
    # Joint direct-sum contraction, off-diagonal extraction, effect-preserving
    # perturbations of the coefficient matrix when Kraus rank exceeds the input.
    d, f, h = 3, 3, 8
    w = iso(f*h, d).reshape(f, h, d)
    v = iso(f*h, d).reshape(f, h, d)
    joint = stack([w, v]).transpose(1, 2, 0, 3).reshape(f,h,2*d)/sqrt(2)
    le(op(joint.reshape(f*h, 2*d)), 1)
    same(2*coefficients(joint, joint)[:, :, :d, d:], coefficients(w, v))
    b = joint.transpose(1, 0, 2)
    require(eliminate(b.reshape(h, -1))[0] == h)
    basis = []
    for i in range(h):
        for j in range(i, h):
            mat = zeros((h, h))
            mat[i, j] = mat[j, i] = 1
            basis.append(mat)
            if i != j:
                imag = mat*1j
                imag[j, i] *= -1
                basis.append(imag)
    basis = stack(basis)
    effects = contract("xij,iua,jub->xab", basis, b.conj(), b).reshape(h*h, -1)
    linear = stack([[z.real for z in row] for row in effects.T] +
                   [[z.imag for z in row] for row in effects.T])
    rank, kernel = eliminate(linear)
    require(rank < h*h)
    delta = contract("x,xij->ij", kernel, basis)
    delta /= 2*op(delta)
    same(delta, dagger(delta))
    same(contract("ij,iua,jub->ab", delta, b.conj(), b), zeros((2*d, 2*d)))
    def choi(a):
        flat = b.reshape(h, -1)
        return dagger(flat) @ a @ flat
    plus, minus = (choi(identity(h) + sign*delta) for sign in [1, -1])
    for c in (plus, minus):
        le(0, min(eigenvalues(c)))
    same((plus+minus)/2, choi(identity(h)))
    require(frobenius(plus-minus) > 1e-5)
    return "Kraus extremality perturbation and direct-sum reduction"


def test_gaussian_projection():
    # Check both geometric normalizations in the Lipschitz argument.
    for d, g, p in [(2, 1, 1), (3, 2, 5), (4, 3, 2)]:
        x = 18*gaussian(d, d*g*p)
        y = 18*gaussian(d, d*g*p)
        def project(z):
            # Clip singular values by left multiplication on the row space.
            cap = 10*sqrt(d*g*p)
            return spectrum(z @ dagger(z), lambda e: cap/sqrt(e) if e > cap*cap else 1) @ z
        a, b = project(x), project(y)
        le(frobenius(a-b), frobenius(x-y))
        a = a / sqrt(d*d*g*p)
        rho = a @ dagger(a)
        le(op(rho), 100/d)
        terminal = first_terminal(d, 3, 5)
        work = vec(3, 2)
        out = contract("hxj,xq,jw->hqw", terminal, a, work)
        le(square(out), 100)
    return "convex projection, marginal cap and inserted terminal norm"


def test_compression():
    for d, p, q, g, f in [(2, 1, 3, 1, 3), (4, 2, 3, 3, 2), (3, 3, 5, 2, 4)]:
        c = iso(f*4, d).reshape(f, 4, d)
        j = coefficients(c, c).transpose(2, 0, 3, 1).reshape(d*f, d*f)
        same(contract("aubu->ab", j.reshape(d, f, d, f)), identity(d))
        sigma = contract("auav->uv", j.reshape(d, f, d, f))/d
        weight = tensor_product(identity(d), spectrum(sigma, lambda e: 1/sqrt(e)))
        h2 = op(weight @ j @ weight)
        le(square(weight @ j), d*h2)
        x = gaussian(d*g, d, p)
        y = gaussian(d*g, d, q)
        m = contract("lai,lbj->abij", x, y.conj())/(d*d*g)
        norm = op(m.reshape(d*d, -1))
        src = m.transpose(0, 2, 1, 3).reshape(d*p, d*q)/sqrt(p*q)
        end = contract("abij,aubv->iujv", m, j.reshape(d, f, d, f))
        end = end.reshape(p*f, q*f)/sqrt(p*q)
        le(nuclear(end), nuclear(src))
        le(nuclear(src), sqrt(d*p)*norm)
        le(nuclear(end), sqrt(h2*d/q)*norm)
    for m, prefix in [(2, 2), (3, 1), (4, 2)]:
        bell = identity(m).ravel()/sqrt(m)
        proj = contract("i,j->ij", bell, bell)
        state = tensor_product(identity(prefix)/prefix, proj)
        same(op(prefix*m*m*state), m*m)
        x = vec(m, 2)
        sigma = x @ dagger(x)
        same(trace(proj @ tensor_product(identity(m)/m, sigma)), 1/(m*m))
    return "weighted Choi bound, compression norms and exact partial-trace cover"


def test_transfers():
    for l in [1, 2, 3, 4]:
        row = sqrt(l)*identity(l)
        bell = identity(l)/sqrt(l)
        same(op(row.reshape(1, -1)), l)
        same(row.T @ row/l, identity(l))
        same(row @ bell, identity(l))
        v = vec(l, 3, 2)
        same(contract("tw,wo,txz->oxz", row, bell, v), v)
        active, ret = 2, l*2
        # Insert on the active input and suffix. Work consists of the
        # l-dimensional work and a separate return register of size ret.
        inserted = contract("xy,ij,vu->vxiyju", identity(active)/sqrt(active),
                            identity(l), identity(ret)).reshape(ret, -1, l*ret)
        full = inserted.reshape(-1, l*ret)
        same(dagger(full) @ full, identity(l*ret))
        horizontal = sum(part @ dagger(part) for part in inserted)
        same(horizontal @ horizontal, ret*horizontal)
        same(op(horizontal), ret)
    for l1, l2 in [(2, 2), (2, 3), (3, 4)]:
        t1, t2 = [sqrt(i)*identity(i) for i in (l1, l2)]
        both = tensor_product(t1, t2)
        same(both, sqrt(l1*l2)*identity(l1*l2))
        same(tensor_product(t1 @ (t1/l1), t2 @ (t2/l2)), identity(l1*l2))
    for f, c in [(2, 3), (3, 2), (4, 2)]:
        d = f*c
        w = identity(d).reshape(f, c, d)
        v = w.reshape(f, c*d)/sqrt(d)
        same(v @ dagger(v), identity(f)/f)
        channel = coefficients(w, w).reshape(f*f, d*d)
        same(channel @ dagger(channel), c*identity(f*f))
        same(square(channel), d*f)
        # Compare with the separate fourth-moment list bounds.
        same(op(dagger(channel) @ channel), d/f)
        same(f*sqrt(square(channel)*op(channel @ dagger(channel))), d*f)
    return "Bell row, staged identities, high projection and exposed low wire"


def test_rank_obstruction():
    # Encoded Bell input with the gauge purified by an untouched copy.
    seen = 0
    for k, g, c in [(4, 2, 2), (8, 2, 2), (8, 2, 4), (6, 2, 3), (4, 4, 1), (4, 4, 4)]:
        d = k*g
        y = d//c
        unitary = iso(d, d).reshape(y, c, k, g)
        v = unitary.transpose(2, 0, 1, 3).reshape(k*y, c*g)/sqrt(d)
        rho = v @ dagger(v)
        same(contract("iyiz->yz", rho.reshape(k, y, k, y)), identity(y)/y)
        same(contract("iyjy->ij", rho.reshape(k, y, k, y)), identity(k)/k)
        require(sum(abs(z) > 1e-10 for z in eigenvalues(rho)) <= c*g)
        dist = nuclear(rho - identity(k*y)/(k*y))
        le(2*max(0, 1 - pow(c/k, 2)), dist)
        vals = eigenvalues(rho)
        fidelity = sum(sqrt(z) for z in vals if z > 1e-12)/sqrt(k*y)
        le(fidelity, c/k)
        # Nonuniform gauge mixtures are still exactly reversible.
        weights = stack(sqrt(i/(sum(range(1, g+1))*k)) for i in range(1, g+1))
        weighted = contract("yckg,g->yckg", unitary, weights)
        psi = weighted.transpose(2, 0, 1, 3).reshape(k*y, c*g)
        rho2 = psi @ dagger(psi)
        a = vec(y, y)
        sigma = a @ dagger(a)
        ref = tensor_product(identity(k)/k, sigma)
        le(2*max(0, 1 - c/k), nuclear(rho2-ref))
        le(nuclear(dagger(psi) @ tensor_product(identity(k)/sqrt(k), a)), c/k)
        recovery = dagger(unitary.reshape(d, d)) @ unitary.reshape(d, d)
        same(recovery, identity(d))
        seen += 1
    return f"{seen} reversible carriers with uniform and nonuniform gauge"


def test_work():
    for m, f, c in [(3, 3, 1), (5, 4, 2), (7, 3, 2)]:
        shift, phase = clock_and_shift(m)
        unitaries = [identity(m), shift, phase] + [iso(m, m) for _ in range(f-3)]
        channel = zeros((f, c, m, f, c, m))
        for j, u in enumerate(unitaries):
            channel[j, :, :, j, :, :] = contract("ab,ij->aibj", identity(c), u)
        full = channel.reshape(f*c*m, -1)
        same(dagger(full) @ full, identity(f*c*m))
        ww = channel.reshape(f, -1, m)/sqrt(f*c)
        horiz = ww.transpose(1, 0, 2).reshape(-1, f*m)
        same(dagger(horiz) @ horiz, identity(f*m)/f)
        words = [(x @ y).ravel() for x, y in product(powers(shift), powers(phase))]
        same(stack(words) @ dagger(stack(words)), m*identity(m*m))
    return "unbounded coefficient algebra compatible with the low cutoff"


def test_hybrid():
    # Spectral groups for a direct sum of output matrix algebras.
    seen, bottom = 0, 0
    for d, sizes in [(4, [1]*16), (8, [1]*24+[2]*4+[3]*2), (5, [1, 2, 2, 3])]:
        cost = sum(i*i for i in sizes)
        require(cost <= d*d)
        env = d
        def instrument():
            dilation = iso(sum(sizes)*env, d)
            start = 0
            out = {}
            for j, size in enumerate(sizes):
                w = dilation[start:start+env*size].reshape(size, env, d)
                start += env*size
                vals, u = hermitian_eigen(output_gram(w))
                w = contract("ui,uhb->ihb", u, w)
                for val, row in zip(vals, w):
                    h = 1/d
                    while h < val:
                        h *= 2
                    out.setdefault((j, h), []).append(row)
            return {k: stack(v) for k, v in out.items()}
        w, v = instrument(), instrument()
        groups = {}
        for (j, h), a in w.items():
            for (k, b), c in v.items():
                if j == k:
                    m = 1 << (sizes[j]-1).bit_length()
                    groups.setdefault((m, h, b), []).append((a, c))
        for (m, h, b), rows in groups.items():
            hs = max(h, b)
            a0 = sum(len(a if h >= b else c) for a, c in rows)
            le(a0*hs, 2*d)
            require(a0*m <= 2*cost)
            tensors = [coefficients(a, c) for a, c in rows]
            mat = stack(row for x in tensors for row in x.reshape(-1, d*d))
            le(square(mat), d*m)
            le(pow(op(mat), 2), hs)
            le(pow(op(mat.reshape(-1, d)), 2), m)
            le(pow(op(stack(row for x in tensors for row in x.transpose(0,1,3,2).reshape(-1, d))), 2), m)
            seen += 1
            bottom += int(hs == 1/d)
    require(bottom)
    # Direct sum Kraus counts and the operator-net size implication.
    for sizes in product(range(1, 5), repeat=3):
        for counts in product(range(5), repeat=3):
            if sum(i*i for i in counts) <= 36:
                require(pow(sum(i*j for i, j in zip(sizes, counts)), 2) <= 36*sum(i*i for i in sizes))
    for f in [2, 3, 4]:
        shift, phase = clock_and_shift(f)
        bells = stack((x @ y / sqrt(f)).ravel() for x, y in product(powers(shift), powers(phase)))
        same(bells @ dagger(bells), identity(f*f))
    return f"{seen} hybrid spectral groups, {bottom} bottom groups and dense coding"


def test_smoothing():
    for d, t, f, m in [(2, 3, 2, 2), (4, 4, 3, 3)]:
        a = first_terminal(d, m, d+2)
        work = vec(m, t)
        b = iso(f*d*t, d*t).reshape(f*d*t, d, t)
        cut = b.copy()
        cut[:, :, -1] = 0
        difference = b-cut
        delta2 = square(contract("hbt,mt->hbm", difference, work))/d
        same(delta2, square(work[:, -1]))
        real = contract("iam,hbt,mt->ihab", a, difference, work)
        le(square(real)/(d*d), delta2)
        require(op(difference.reshape(-1, d*t)) > 0.99)
    return "tracial transfer with a state-dependent program cutoff"


def test_program_projection():
    # The Choi experiment with one input Bell pair and one prior Bell pair.
    # Random finite projections test the identity only, not the uniform net.
    for d, h in [(2, 4), (4, 3), (4, 4)]:
        n = d*h
        basis = iso(n, n//2)
        proj = basis @ dagger(basis)
        w = stack([proj, identity(n)-proj])
        bell = identity(n)/sqrt(n)
        rows = stack(x @ bell for x in w)
        rho = zeros((2*n, 2*n))
        witness = zeros(rho.shape)
        for i in range(2):
            slot = slice(i*n, (i+1)*n)
            rho[slot, slot] = (dagger(rows[i]) @ rows[i]).T
            witness[slot, slot] = w[i].T
        same(witness @ witness, witness)
        same(rho, witness/n)
        same(trace(witness @ rho), 1)
        inserted = w.reshape(2, n*d, h)/sqrt(d)
        same(sum(dagger(x) @ x for x in inserted), identity(h))
        for x in inserted:
            le(op(x), 1)
        # Full port: an untouched register beside the projected outcome.
        ell = 2
        bell_vector = identity(ell).reshape(-1)/sqrt(ell)
        joint = tensor_product(contract("i,j->ij", bell_vector, bell_vector), rho)
        same(contract("aiaj->ij", joint.reshape(pow(ell, 2), 2*n, pow(ell, 2), 2*n)), rho)
        full_gram = tensor_product(identity(ell)/ell, dagger(inserted[0]) @ inserted[0])
        le(op(full_gram), 1/ell)
    require(2*Q(16, 100)+Q(1, 250) == Q(324, 1000) < Q(33, 100))
    require(Q(1, 1)/((1-Q(1, 4))*(1+Q(1, 2))) == Q(8, 9) < Q(9, 10))
    require(Q(2, 3)+Q(1, 16) < Q(3, 4))
    return "projective measurement Choi witness and scalar tail constants"


HALF, QUARTER = Q(1, 2), Q(1, 4)


def carrier_rate(kap):
    """Sufficient rate for the two intermediate tests with a small program."""
    return min(1-2*kap, HALF-kap/3, Q(7, 12)-2*kap/3)


def design(N, kap, rate, nu, exhaust=False, zfrac=Q(0)):
    gap = min(kap, 1-2*kap-rate, nu-rate/2, nu-2*rate+HALF, rate-nu,
              HALF-kap/2-nu, 1-kap-rate-nu, Q(5, 4)-2*kap-rate-nu, nu-HALF+kap)
    S = int(N*gap/200)
    require(S > 20, gap)
    k, n, e, b = int(rate*N), int(nu*N), N//2-S, int(2*kap*N)+S
    g, z = 2*n-k, int(N*zfrac)
    require(0 < n < k < 2*n and b >= 2*kap*N)
    lo, hi = k-n, min(n, e-k)
    require(hi-lo >= 199*S-3)
    p0 = (lo+hi)//2
    require(0 < p0 < n and n-p0 < g and p0 < e-k)
    last = (b//2)//S
    def cases():
        if exhaust:
            yield from range(last+1)
            return
        # For each j parity, ceilings are affine until a positive-part
        # threshold or the last truncated cap. Check endpoints on both sides.
        points = [0, last, (2*n+b-2*e+8*S)//S, (2*e-8*S-4*n)//S-1]
        yield from sorted({u+i for u in points for i in range(-5, 6) if 0 <= u+i <= last})
    count = 0
    for j in cases():
        a = b-j*S
        c = min(b//2, (j+1)*S)
        require(c >= j*S and a+c <= b+S)
        s = max(0, n+(a+1)//2-e+4*S)
        require(2*(n-s)+a <= 2*e-8*S and 2*n+c <= 2*e-8*S)
        require(0 <= s < n)
        if s:
            r = max(0, 2*n+(c+1)//2-e+4*S)
            require(0 <= r < n and 4*n-2*r+c <= 2*e-8*S)
            require(4*s + r + 2*z < 2*g and s+r+z < g, kap, rate, nu, s, r, g)
        count += 1
    return count


def test_widths():
    require(carrier_rate(QUARTER) == Q(5, 12))
    require(carrier_rate(QUARTER)-Q(2, 5) == Q(1, 60))
    require(carrier_rate(Q(5, 16)) == Q(3, 8))
    R, nu = Q(41, 100), Q(33, 100)
    s, r = nu-QUARTER, 2*nu-HALF
    require(nu+HALF-2*R == 2*nu-R-s-r == 2*nu-R-2*s-r/2 == Q(1, 100))
    require(2*s+r > 2*nu-R)
    total = design(pow(10, 12)+37, QUARTER, R, nu, True, Q(1, 250))
    designs = 1
    for i in range(1, 301):
        kap = Q(i, 903)
        lim = carrier_rate(kap)
        require((1-kap)/2 < lim <= min(1-2*kap, HALF-kap/3))
        if kap <= QUARTER:
            require(lim == HALF-kap/3)
        for alpha in [HALF, Q(99, 100), Q(99999, 100000)]:
            rate = (1-alpha)*(1-kap)/2 + alpha*lim
            lo = max(rate/2, 2*rate-HALF)
            hi = min(rate, HALF-kap/2, 1-kap-rate, Q(5, 4)-2*kap-rate)
            require(lo < hi)
            total += design(pow(2, 109)+3*i, kap, rate, (lo+hi)/2)
            designs += 1
    for b in range(1, 45):
        for step in range(1, b+2):
            for m in range(b//2+1):
                j = m//step
                a, c = b-j*step, min(b//2, (j+1)*step)
                require(b-m <= a and m <= c and a+c <= b+step)
    return f"{designs} rational interior designs and {total} rounded cap pairs"


def test_paths():
    checked = 0
    for e in range(2, 18):
        for b in range(1, 2*e):
            for n in range(1, e+1):
                s_a = max(0, n+(b+1)//2-e)
                min_b = max(0, 2*n-e)
                pairs = [(x, y) for x in range(n+1) for y in range(n+1)
                         if 2*(n-x)+2*(n-y) <= 2*e]
                require(min(min(n, x+y) for x, y in pairs) == min_b)
                require(min(2*x+y for x, y in pairs) == min_b)
                for k in range(n+1, min(e, 2*n)+1):
                    if k > n+e-k or s_a+min_b > 2*n-k or not s_a:
                        continue
                    require(6*k <= 6*e-b)
                    checked += 1
    require(checked > 0)
    for p, t, f in product(range(1, 31), range(1, 8), range(1, 9)):
        # Square the program interpolation inequality, then square again.
        require(min(p*p, Q(pow(t, 4)*f*f, p*p)) <= t*t*f)
    return f"two-sided trades, {checked} feasible finite width triples and band interpolation"


def test_asymmetric():
    tested = 0
    for ea in range(2, 11):
        for eb in range(ea, 12):
            n = ea+eb
            for k in range(1, ea+1):
                # Minimize both physical losses by using the largest prefixes.
                for a in range(max(1, 2*k-eb), ea+1):
                    for b in range(max(1, 2*k-ea), eb+1):
                        if k > a+b:
                            continue
                        for cost in range(1, 2*ea+1):
                            s = max(0, a-ea+(cost+1)//2)
                            r = max(0, 2*b-eb)
                            if s and s+r <= a+b-k:
                                require(6*k <= 2*n+2*ea-cost)
                                tested += 1
                            if 6*k > 3*n-cost:
                                require(s > 0 and s+r > a+b-k)
    require(tested > 0)
    # A nonuniform binary tree and all admissible per-leaf quantum widths.
    paths = ("00", "01", "100", "1010", "1011", "11")
    require(not any(a != b and a.startswith(b) for a, b in product(paths, repeat=2)))
    require(sum(Q(1, pow(2, len(x))) for x in paths) == 1)
    for r in range(2, 9):
        require(sum(pow(4, (2*r-len(x))//2) for x in paths) <= pow(4, r))
    return f"{tested} unequal-width choices and prefix-free hybrid accounting"


def main():
    global rng, TOL
    uniform_checks()
    suffix = (test_designs, test_suffix, test_four_moment, test_flattenings,
              test_prepared_pairing, test_residual_split, test_channorm,
              test_offsets, test_twirl)
    carrier = (test_coefficient_norms, test_four_arrangements, test_program_pairing,
               test_extreme, test_gaussian_projection, test_compression,
               test_transfers, test_rank_obstruction, test_work, test_hybrid,
               test_smoothing, test_program_projection, test_widths, test_paths,
               test_asymmetric)
    for name, seed, tolerance, group in (
            ("Unrestricted quantum suffix", 3790417, 3e-9, suffix),
            ("Carrier comparisons and obstructions", 37925019, 2e-9, carrier)):
        print(name)
        rng = random.Random(seed)
        TOL = tolerance
        for test in group:
            print("PASS", test())
    print("All finite checks passed. The asymptotic security argument is analytic.")


if __name__ == "__main__":
    main()
