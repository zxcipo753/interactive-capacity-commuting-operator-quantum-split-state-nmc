# Uniform Polynomial-Time Interactive Capacity for Commuting-Operator Quantum Split-State Non-Malleable Codes

Qian Peng and Peiwei Wu · December 31, 2026  
Corresponding author — [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Paper](main.pdf) · [LaTeX source](main.tex) · [Finite checks](verify.py)

**Version 1.1.0** extends the [first release, v1.0.0 (DOI 10.5281/zenodo.25849014)](https://doi.org/10.5281/zenodo.25849014). That release proved the lower bound $F$ and exact capacity at zero and on $[1/3,1/2)$. Construction II and Lemma A.1 yield Proposition 2, adding the exact interval $[15/46,1/3)$. The two versions share the manuscript date.

## Interactive capacity

Two laboratories receive quantum shares whose lengths differ by at most one qubit. They can interact adaptively using arbitrary commuting prior correlations. Each classical bit costs one unit and each qubit costs two, summed over both directions on every path. Write $N$ for total storage in qubits and $b_N$ for the worst-case communication cap.

For budgets with $b_N/(2N)\to\kappa$, the capacity $C_2(\kappa)$ is the supremum of achievable $\liminf_{N\to\infty} k/N$ with exact recovery and vanishing uniform simulation error.

**The capacity is $1-2\kappa$ for $15/46\le\kappa<1/2$.** It is $1/2$ at zero. For every $0\le\kappa<1/2$ we prove

$$
F_+(\kappa)=\min\left\{1-2\kappa,\ \frac{1-\kappa}{2}+\frac{\max\{4\kappa-1,0\}}{28}\right\}
\le C_2(\kappa)\le U(\kappa)=\min\{1/2,1-2\kappa\}.
$$

**Direct theorem.** For each fixed $0<R<F_+(\kappa)$, one code family achieves rate $R$ eventually for every budget sequence with $\limsup_{N\to\infty} b_N/(2N)\le\kappa$. The starting length can depend on the sequence. The error exponent depends only on the design margins.

The keyless encoder and joint decoder run in uniform polynomial time at fixed rational design margins. The generator takes $(N,k)$ with integer message width $k=\lfloor RN\rfloor$. Honest recovery is exact on every choice of coins. For each strategy one mixture of identity and fixed replacement works on all inputs and references with exponentially small full diamond-norm error.

| Budget $\kappa$ | First construction $F$ | Combined lower bound $F_+$ | Upper bound $U$ | Gap |
| --- | --- | --- | --- | --- |
| $0$ | $1/2$ | $1/2$ | $1/2$ | $0$ |
| $1/4$ | $3/8$ | $3/8$ | $1/2$ | $1/8$ |
| $3/10$ | $7/20$ | $5/14$ | $2/5$ | $3/70$ |
| $15/46$ | $31/92$ | $8/23$ | $8/23$ | $0$ |
| $17/52$ | $35/104$ | $9/26$ | $9/26$ | $0$ |
| $1/3$ | $1/3$ | $1/3$ | $1/3$ | $0$ |
| $2/5$ | $1/5$ | $1/5$ | $1/5$ | $0$ |

The first construction gives $F=\min\{(1-\kappa)/2,1-2\kappa\}$. The second extends the exact interval down from $1/3$. At positive budgets below $15/46$ the capacity remains open. The gap equals $\kappa/2$ up to $1/4$ and $(15-46\kappa)/28$ from there to $15/46$.

## How the proof works

Sections 2–9 give the first construction. A signed difference of four accepting channels lets the proof choose a different register to average in each interference term. Reversing the comparisons restores a physical channel independent of the hidden seed.

Sections 10–14 add a pair of field elements at each site. The quotient formed from the sum of the pairs masks the last logical qubits. When one site sends most of the communication, the other can prepare its entire return before receiving the real input. On the remaining histories the proof reads just a prefix of the larger sender's word. The suffix is a measured outcome. Both complete words still enter the decoder. A single spectral projection covers all prefixes, and a Walsh estimate charges the reference on just one side of a signed pairing.

Reading both words in full in this comparison would give an increment of $(4\kappa-1)/32$ above $(1-\kappa)/2$ before meeting the ceiling at $17/52$. The prefix comparison gives $(4\kappa-1)/28$ and meets it at $15/46$. The slope of the increment increases from $1/8$ to $1/7$, a relative gain of $1/7$ or about 14.3%. Section 14.4 derives both thresholds from the width inequalities.

Section 15 proves the two converse bounds. Section 16 explains the limitation of the first compression argument. The comparison with [Peng and Wu, *Exact Capacities and Pure-Exponential Error for Quantum Split-State Non-Malleable Codes against Commuting Operators*](https://doi.org/10.5281/zenodo.25842625) distinguishes unrestricted interaction from restricted joint returns. All estimates used for the construction and converse are proved in the manuscript.

The [bounded-depth paper](https://doi.org/10.5281/zenodo.25840111), Appendix B.1, transfers a positive comparison of error $\delta$ for products of commuting local suboperations to interactive error at most $\min\{2,4\cdot 2^b\delta\}$. The present proof controls the errors on complete cuts of the communication tree.

Appendix A includes a sampler for arbitrary fixed Pauli subspaces with a side algebra. Appendices B–D prove the public-tree alignment and header estimates. Appendix E supplies the logical rotation for Construction I and Lemma A.1 supplies it for Construction II. Appendices F–I establish the four-row test, including the reduction to tracial arrays, the matching and projection constructions, and the aggregate bound after the tag-dependent spectral cuts.

## Reproduction

The distribution contains the eight files linked here. Check the supplied [SHA256SUMS.txt](SHA256SUMS.txt) before rebuilding, since the PDF creation time can affect the digest. Run these commands in the directory containing the files.

```sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B -W error verify.py
tectonic main.tex
```

The verifier uses only the Python standard library and exact integer, rational and rational-complex arithmetic. The 27 deterministic groups have the following scope.

| Groups | Finite checks |
| --- | --- |
| 1–8 | Pauli coefficients and histories, Choi pullbacks, public-tree weights and the suffix projection under a change of basis, grid intersections, symplectic partners, partial traces, prefixes and complementary flags |
| 9–14 | List recovery, frame synthesis and reversible erasure, binding, syndromes, purity, identity coefficients and the small color system |
| 15–19 | Product characters, affine fibers, spectral cuts, the two-tag example, crossed adjoints and cancellation on matrix units |
| 20–21 | Projected references with a center and fixed-tag pullbacks with frame averaging |
| 22 | 840 rational budgets and 2,520 synthetic width-inequality examples for Construction I |
| 23 | All 67 two-qubit Pauli subspaces, the history right inverse, phases and coset weights for all ordered pairs of transvections |
| 24 | Quotient fibers over fields of orders 4, 8 and 16, signed pairings in both orientations, the one-reference estimate, conditional distances and product binding |
| 25 | Resolvent inequalities, copy covers for two outcomes, diagonal weights, a spectral projection mixing prefixes and the effect of a late quantum output |
| 26 | The two crossings and incremental slopes, stopped-tree assignments and 1,284 synthetic width-inequality examples for Construction II with two rounding rules |
| 27 | Four-row arithmetic with and without a partial final chunk, subfield divisibility, the two tag scales, total tag length and expansion exponent |

Groups 22 and 26 check inequalities near $N=2^{384}$ using $2\lfloor t/16\rfloor$ as a proxy for $H$. Group 22 allows $a,u,v,t$ that need not be powers of two. Group 26 substitutes $t$ for $m_0$ in $B_4$. These figures describe overheads only.

Group 27 separately derives $L=\lceil n/m_0\rceil$, $H=2D_0L(b_1+b_2)$ and $B_4=200(m_0+H+2t+1)$ with $m_0\ne t$. It checks the width conditions in Appendix I.1 for illustrative list parameters. It does not construct the list or establish the constants of Lemma H.3.

Group 22 also tests a numerical comparison curve $A=\max\{1/2-\kappa,\min\{(3-\kappa)/8,1-2\kappa\}\}$ without an achievability claim for that calculation. Groups 10 and 16 use small algebraic examples outside the asymptotic design rules, with $u=\ell_z=2$ and $v=3$ respectively. Group 17 checks an example in which a per-word expectation rises to $5/4$ times its cap while the aggregate remains bounded. These finite tests do not implement the asymptotic code or certify the analytic security estimates and error exponents.

## Citation and license

[CITATION.cff](CITATION.cff) describes the software and gives the preprint as the preferred citation. [.zenodo.json](.zenodo.json) contains the deposit metadata. The manuscript and its source are licensed under [CC BY 4.0](LICENSE). The verification script includes the MIT License.
