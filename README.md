# Uniform Polynomial-Time Interactive Capacity for Commuting-Operator Quantum Split-State Non-Malleable Codes

Qian Peng and Peiwei Wu  
Version 1.2.0 · First released December 31, 2026 · Revised January 1, 2027

[Concept DOI](https://doi.org/10.5281/zenodo.25849013) · [First release](https://doi.org/10.5281/zenodo.25849014) · [GitHub repository](https://github.com/zxcipo753/interactive-capacity-commuting-operator-quantum-split-state-nmc)

## Results

The two shares contain $N$ qubits in total. The worst-case communication charge counts one unit per classical bit and two per qubit over both directions. The charge divided by $2N$ tends to $\kappa$. In the coding problem a single simulator per strategy must approximate the joint decoded channel on every extension of the message. The observer receives neither the transcript nor the laboratories' private work.

| Setting | Proven rate | At $\kappa=1/4$ |
| --- | --- | --- |
| Uniform polynomial-time codes against unrestricted commuting operators | $\min\{1-2\kappa,(1-\kappa)/2+\max(4\kappa-1,0)/28\}$ | $3/8$ |
| Existential codes against unrestricted commuting operators | $\min\{1-2\kappa,1/2-2\kappa/5\}$ | $2/5$ |
| Restricted-program suffix and physical-erasure tests | $1/2-\kappa/3$ for $0<\kappa\le 1/4$ | $5/12$ for the tests only |

The first two rows give suprema of proven achievable rates for $0\le\kappa<1/2$. At fixed strict margins the codes recover exactly and have exponentially small full diamond error. The converse is $\min\{1/2,1-2\kappa\}$. Both coding bounds meet it at zero, where capacity is $1/2$. Uniform polynomial-time codes attain $1-2\kappa$ as a supremum on $[15/46,1/2)$. The existential construction uses a single public unitary chosen by a Haar argument at each length. It extends the unrestricted equality interval to $[5/16,1/2)$. Efficient selection and implementation of this unitary remain unproved.

The last row concerns a test before decoding. The terminal writing the free return has a quantum program of dimension $t=2^{o(N)}$. The ceiling $R\le 1/2-\kappa/3$ holds for all staged suffix comparisons with the stated active and retained copy budgets, universal joint observation and physical-erasure Choi cover, even with arbitrary commuting work and two-sided splitting. A Haar half-rank projection on a Bell experiment gives a Schmidt-number separation of at least $1/4$ in full trace norm when $tf=o(d)$ for equal bare and prior dimensions $d$ and free port dimension $f\ge 2$. The input copy in that experiment is unavailable to the decoder.

Unrestricted capacity remains open for $0<\kappa<5/16$. In particular, the bounds are $2/5\le C_2(1/4)\le 1/2$. The $5/12$ comparison threshold gives no additional bound on this capacity.

## Finite checks

Run the following command from the directory containing the release files with Python 3.8 or later.

```sh
python3 -I -B verify.py
```

The script uses only the standard library. It reads no project files and requires no network access. A successful run prints 51 passing groups and exits with status zero.

- The 27 groups for the uniform constructions use rational arithmetic, finite fields and small matrix examples. The width examples use synthetic overheads.
- The 9 quantum suffix groups check the fourth moment, partial returns, unfolding, Choi repair, offsets, signed masks and 901 rational designs.
- The 15 carrier groups check coefficient arrangements, program and instrument calculations, erasure and transfer examples, projection identities, another 901 rational designs and the path inequalities.

The two added suites use fixed-seed complex floating-point examples with tolerances of $3\times10^{-9}$ and $2\times10^{-9}$, respectively. Width and rate comparisons use integers and rational numbers. The finite projection examples check the Choi identity and scalar estimates. The concentration argument, uniform Schmidt-number bound, operator estimates in arbitrary dimension and asymptotic coding theorems are proved analytically in `main.tex`.

## Citation and licensing

Use the preferred citation in `CITATION.cff` for the paper, with concept DOI [10.5281/zenodo.25849013](https://doi.org/10.5281/zenodo.25849013). The manuscript is licensed under CC BY 4.0 as set out in `LICENSE`. The MIT license for `verify.py` is included in its header.
