# Uniform Polynomial-Time Interactive Capacity for Commuting-Operator Quantum Split-State Non-Malleable Codes

Qian Peng and Peiwei Wu · 2026-12-31  
Corresponding author — [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Finite checks](verify.py)

## Result

Two laboratories tamper with quantum shares whose lengths differ by at most one qubit. They return both shares to one decoder. For $N$ stored qubits, the worst-case budget counts one unit per classical bit and two per qubit across both directions. Write $\kappa$ for an upper bound on the limit superior of this cost divided by $2N$.

For $0\le\kappa<1/2$, every fixed rate $0<R<F(\kappa)$ is achievable, where

$$
F(\kappa)=\min\{(1-\kappa)/2,\ 1-2\kappa\}.
$$

For a fixed rational design with strict margins, the uniform polynomial-time generator takes $(N,k)$ with integer message width $k=\lfloor RN\rfloor$. It need not compute an arbitrary real rate from $N$. The complexity bound depends on the margins. Encoding and joint decoding are keyless and honest recovery is exact. For every interactive commuting-operator strategy the decoded channel is within $2^{-cN}$ in full diamond norm of a mixture of identity and fixed replacement. One simulator per strategy works for all inputs and references.

| Budget fraction | Baseline $B$ | Lower bound $F$ | Converse $U$ |
| --- | --- | --- | --- |
| 0 | 1/2 | 1/2 | 1/2 |
| 1/7 | 5/14 | 3/7 | 1/2 |
| 1/4 | 1/4 | 3/8 | 1/2 |
| 1/3 | 1/6 | 1/3 | 1/3 |
| 2/5 | 1/10 | 1/5 | 1/5 |

Peng and Wu, [*Exact Capacities and Pure-Exponential Error for Quantum Split-State Non-Malleable Codes against Commuting Operators*](https://doi.org/10.5281/zenodo.25842625) (2026), Theorems B–D, give the converse $U=\min\{1/2,1-2\kappa\}$, the uniform baseline $B=1/2-\kappa$ and capacity $1/2$ at zero. Their Proposition 38.3 proves that capacity equals $U$ on this budget range for a restricted class of joint returns. Its existence proof uses a common Haar unitary. The restriction on the sum of operator Schmidt ranks in one of its classes does not follow from a communication cap.

Here the lower bound $F$ holds for **unrestricted interactive commuting-operator strategies**. It determines the capacity $1-2\kappa$ throughout $1/3\le\kappa<1/2$ as a supremum of strict rates. For $0<\kappa<1/3$ the gain $F-B$ is $\kappa/2$. The remaining gap $U-F$ is $\min\{\kappa/2,(1-3\kappa)/2\}$, and capacity there remains open.

## Reading the proof

Sections 2–4 give the parameters, logical data and circuit. Section 5 delays the primary and secondary replies successively. On primary change, Section 6 averages a short mask while keeping the derived word bound to the purity labels. Averaging one site per pairing cancels a signed difference of four experiments. The proof then undoes the delays. Section 7 isolates the identity component on primary equality. Sections 8–9 compare the two surviving marginals separately using a physical compression fixed independently of the hidden seed and construct the simulator. Section 10 reproduces the interactive converse. Section 11 derives the obstruction $2k\le e+q+g/2+o(N)$ for a comparison against every fixed compression of a reversible marginal. It applies to that proof method only.

Appendices A–D establish the sampler, public-tree alignment, header key and six-query bound. Appendix E proves the short rotation estimate. Appendices F–I prove the reduction to tracial arrays, the ordered matching and projection constructions, and the four-row estimate. All proofs and bibliography entries are in the one LaTeX file.

In Appendix I, the per-word cap in (I.3) is used before the tag-dependent spectral cuts. For the tail, sum words within each bin at fixed tag, then sum bins and tags on the original support before summing the right blocks. The aggregate bound survives even when a compressed per-word sum exceeds its original cap.

## Reproduction

This distribution contains eight files. [main.tex](main.tex) and [main.pdf](main.pdf) are the manuscript source and compiled paper. [verify.py](verify.py) contains the finite checks. [CITATION.cff](CITATION.cff) and [.zenodo.json](.zenodo.json) give citation and deposit metadata. [LICENSE](LICENSE) contains the manuscript license. [SHA256SUMS.txt](SHA256SUMS.txt) covers the other seven files, including this [README.md](README.md).

Run the commands below from this directory with Python 3 and Tectonic. The offline build requires the TeX resources to be cached locally. Verify the distributed checksums before rebuilding, since PDF creation metadata can change the checksum.

```sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B -W error verify.py
tectonic --only-cached --untrusted main.tex
```

The Python program uses only the standard library. Its 22 deterministic groups use exact integers and rational complex numbers.

| Groups | Finite calculations |
| --- | --- |
| 1–8 | Pauli coefficients and histories, Choi pullbacks, tree weights, grid intersections, symplectic partners after a basis change, two partial traces of a pure state, prefixes and complementary flags |
| 9–14 | Two-variable list recovery, Pauli frames and reversible erasure, binding, syndromes, purity, identity coefficients and a small color system |
| 15–19 | Product characters, direct one-bit and selected two-bit fiber sums against their Walsh expressions, spectral splitting, a two-tag bin cut, crossed adjoints and cancellation on matrix units |
| 20–21 | Projected references with a center and a fixed-tag pullback with frame averaging |
| 22 | 840 rational budgets, three strict rates per budget and selected exact values |

Groups 10 and 16 use small algebraic examples outside the asymptotic design rules. The erasure example takes $u=\ell_z=2$, outside $\ell_z\le u/16$. The mask calculation uses $v=3$ over $\mathbb F_8$, whereas the construction takes a power of two for $v$. Group 17 reproduces a two-dimensional example where the cut raises a per-word expectation to $5/4$ times its cap while the aggregate remains bounded by the identity.

Group 22 checks the gain over the published baseline $B$ separately from the numerical comparator `auxiliary` (formerly `old`),

$$
A(\kappa)=\max\{B(\kappa),\min\{(3-\kappa)/8,1-2\kappa\}\}.
$$

No attainability claim attaches to $A$. For $0<\kappa<1/3$ the numerical difference $F-A$ is $\min\{\kappa/2,(1-3\kappa)/8\}$. The rounding examples use synthetic widths at total lengths near $2^{384}$. The checks do not implement the asymptotic code or certify the security estimates, capacity theorem or error exponent.

## Citation and license

Cite the preprint by Qian Peng and Peiwei Wu, dated December 31, 2026. The `preferred-citation` in [CITATION.cff](CITATION.cff) identifies that article, as does [.zenodo.json](.zenodo.json). The top-level software entry in the CFF describes the companion program.

The manuscript ([main.tex](main.tex) and [main.pdf](main.pdf)) is licensed under [Creative Commons Attribution 4.0 International](LICENSE) (CC BY 4.0). The verification script [verify.py](verify.py) is licensed under the MIT License. Its full MIT notice is at the top of the file.
