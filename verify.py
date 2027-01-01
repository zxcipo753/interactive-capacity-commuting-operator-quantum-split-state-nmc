#!/usr/bin/env python3
"""Finite checks for interactive quantum split-state non-malleable coding.

The examples exercise individual identities and dimension inequalities.
They do not establish the asymptotic security bounds. The v=3 mask and
the two-bit erasure index are small algebraic examples outside the
asymptotic design rules. The rate tests use synthetic overheads for
width inequalities. The row test separately checks the tag arithmetic
for given list parameters. The auxiliary curve in rate_test is numerical
only. No coding theorem is claimed for it.

All complex entries are pairs of rational numbers. There are no inputs,
random tests, package dependencies or network calls. Run with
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
        check(add(*(scale(Q(1, 2**b), avg(aops)) for _, a, b, aops, bops in nodes))
              == I, "Alice fair receipts")
        check(add(*(scale(Q(1, 2**a), avg(bops)) for _, a, b, aops, bops in nodes))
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
    check(zeroes[0] == 16**3 and max(zeroes[1:]) <= 3*16**2, "group bias")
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
                h = mul(h, scale(Q(1, 2), add(eye(4), scale((-1)**(signs >> i & 1), p))))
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
        todo = list(used)
        while todo:
            x, y = todo.pop()
            for pt in zip(nbr(x, a), nbr(y, b)):
                if pt not in used:
                    todo.append(pt)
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
                check(2*direct == had[0]+(-1)**bit*had[k] and abs(direct) <= 16,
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
        check(sum((-1)**pairing(v,x) for x in perp) == len(perp)*int(v in labels),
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
        u = s//(2**50)
        a = s//(2**10)
        v = a//(2**10)
        cutoff = v//128
        t = cutoff//(2**16)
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
            widths(kap,r*lim,2**384+j%3-1)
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
                        square_a[t] += u[t]**2
                        square_b[t] += v[t]**2
                    free, fixed = (v, u[q]) if capped_a else (u, v[q])
                    picked += free[dual[z]]**2
                    transformed += fixed*(q*free[dual[z]]-sum(free[:q]))
                check(q*direct == transformed, "signed quotient pairing by two calculations")
                # The row matrices have diagonal summed Gram matrices by orthogonality.
                for data, sums in ((aa, square_a), (bb, square_b)):
                    counts = Counter(j for _, j, _ in data)
                    check(all(sums[t] == q*q*counts[t] for t in range(q+1)),
                          "operator Parseval on the row domain")
                check(picked <= sum((square_b if capped_a else square_a)[:q]),
                      "sum over source states on only one vector")
                check(Q(direct, 2*na*nb*q)**2 <= 4*q*Q(1 << (2*g), 1 << c),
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
    eps = Q(1, 10**9)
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
            widths(kap, portion, cost, 2**384+i%3-1, grid)


def row_width_test():
    """Appendix I.1 arithmetic for an exact division and a padded last chunk.

    D0 and rho are illustrative inputs. This does not construct the list
    of maps in Lemma H.3 or establish its constants.
    """
    cutoff, m0, t = 2**188, 2**168, 2**171
    d0, gamma, rho = Q(1, 2**16), Q(1, 2**24), Q(1, 2**26)
    D0, L_star = 5, 2**24
    b2, b1 = 2**116, 2**52
    r = cutoff//1000
    for n, expected_chunks in [(2**192, 2**24), (3*2**190+1, 3*2**22+1)]:
        n0 = 1 << (n-1).bit_length()
        check(n0//2 < n <= n0 and 0 < cutoff < n, "padded right word and cutoff")
        check(d0*n0 <= r-1 and 64*gamma*(n+n0) <= r, "row entropy reserves")
        check(2**16*m0 <= cutoff and n0 % m0 == 0 and m0 != t,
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
        check(16*(L_star+1)*H <= r and 2**16*H <= cutoff, "aggregate tag bounds")
        B4 = four_row_cost(m0, H, t)
        # Independent count using t = 8*m0 and the known number of chunks.
        check(B4 == 200*(17*m0+10*expected_chunks*(2**52+2**116)+1),
              "four-row product expansion exponent")
        check(B4 < cutoff and 4*H < t and H+8*t < cutoff and 10000*t < cutoff,
              "tag, purity and expansion reserves")


def main():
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
    print("All finite checks passed. The asymptotic security argument is analytic.")


if __name__ == "__main__":
    main()

