# The super-easy Weingarten formula

**Teo B and Claude F, December 2026**

We discuss a minimal unification of the Weingarten formulae for the easy quantum groups, for the symplectic groups, and for the twists, based on Kronecker symbols with 2 signs $`q,\varepsilon=\pm1`$, which count the crossings between different indices, and between all indices.

## Summary

Let $`q,\varepsilon=\pm1`$, with $`N`$ even when $`\varepsilon=-1`$, the indices being then grouped into pairs. A closed subgroup $`G\subset U_N^+`$ is called super-easy when its Tannakian category is spanned by certain maps $`T_\pi^{q\varepsilon}`$, indexed by a category of partitions. The entries of these maps are the usual Kronecker symbols at $`\varepsilon=1`$, and the symplectic Kronecker symbols at $`\varepsilon=-1`$, multiplied by signs $`q^{n(i)+n(j)}`$, which count the crossings between the strings carrying different indices. The main results are as follows:

* **Weingarten formula.** The maps $`T_\pi^{q\varepsilon}`$ satisfy the same rules as the usual maps $`T_\pi`$, with the loop being worth $`\varepsilon N`$, and the Haar integration over $`G`$ is given by a Weingarten formula, involving Kronecker symbols with 2 signs. The Gram matrix is $`\varepsilon^{|\sigma|}(\varepsilon N)^{|\pi\vee\sigma|}`$, so it does not depend on $`q`$, and it depends on $`\varepsilon`$ via $`N\to\varepsilon N`$, up to signs.

* **Examples.** At $`q=\varepsilon=1`$ we obtain the easy quantum groups, and at $`q=-1`$, $`\varepsilon=1`$ their Schur-Weyl twists. The pairings and the noncrossing pairings produce $`O_N\subset O_N^+`$ and $`O_N'\subset O_N^+`$ at $`\varepsilon=1`$, and $`Sp_N\subset Sp_N^+`$ and $`Sp_N'\subset Sp_N^+`$ at $`\varepsilon=-1`$, with $`Sp_N'`$ being a twisted symplectic group, whose coordinates commute or anticommute. The Gram and Weingarten matrices are worked out explicitly for 4 and 6 points, up to size 15, along with many integrals.

* **Analysis.** The Gram determinant for the pairings is a product of contributions of the pairings, coming from Young diagrams via the Robinson-Schensted correspondence, and from Chebycheff polynomials in the free case. The laws of the truncated characters and of the coordinates do not depend on $`q`$, and with $`N\to\infty`$ the variable $`\sqrt{N}u_{11}`$ becomes real Gaussian or semicircular at $`\varepsilon=1`$, and complex Gaussian or circular at $`\varepsilon=-1`$. The discrete duals of $`O_N'`$ and $`Sp_N'`$ are amenable, and have polynomial growth.

* **Rigidity.** A family of maps satisfying the above rules with parity $`\varepsilon=-1`$ can only be indexed by pairings, and the parity is determined by the quantum group, when $`u\sim\bar u`$ is irreducible. For a balanced compact group $`G`$, the classical version of the twist $`G'`$ is the normalizer in $`G`$ of the diagonal group of signs.

* **Decorated partitions.** The classical version of $`Sp_N'`$ is the group $`SU_2\wr S_m`$ with $`N=2m`$, which is not super-easy. Its fixed vectors are spanned by vectors $`\xi_{\pi\nu}`$ indexed by the partitions with even blocks, decorated by noncrossing pairings, with Gram matrix $`(-1)^{k/2}m^{|\pi\vee\pi'|}(-2)^{|\nu\vee\nu'|}`$. With $`m\to\infty`$ the main character follows a compound Poisson law, with semicircular jumps.

* **Gradings.** All the above fits into the framework of the vector spaces graded by an abelian group, with the flip twisted by a bicharacter and by a parity, and the twisting operation can be performed at the level of the maps.

## Contents

* `037.pdf`, `037.tex`: the paper.
* `partitions.py`, `twist.py`, `symplectic.py`, `axioms.py`, `matrices.py`, `gram.py`, `coordinates.py`, `classical.py`, `wreath.py`: the programs used in the paper.

## Programs

| File | Content | Section |
| --- | --- | --- |
| `partitions.py` | Basic tools, used by the other programs: set partitions, kernels of multi-indices, the usual maps $`T_\pi`$, and the signature of the partitions having even blocks, computed by counting the switches | 2 |
| `twist.py` | Checks that the Schur-Weyl twists of the maps $`T_\pi`$ are obtained by conjugating with diagonal matrices of signs, for the partitions with even blocks having at most 6 points, and that the twisting is compatible with the tensor products and the compositions | 2 |
| `symplectic.py` | Checks that the vectors associated to the pairings are fixed by the symplectic group, computes their Gram matrix, and checks the signs which appear in the noncrossing case | 3 |
| `axioms.py` | Checks the rules for the tensor products, compositions and adjoints, for the 4 families of maps $`T_\pi^{q\varepsilon}`$, as well as the crossing rule for the twisted symplectic maps | 3, 4 |
| `matrices.py` | Checks, with exact arithmetic, all the Gram and Weingarten matrices given in the paper, for 4 and 6 points, for the hyperoctahedral group, and for the decorated partitions of 4 points, and the integrals computed with them | 5, 11 |
| `gram.py` | Checks the formulae for the Gram determinants of the pairings, in the classical, free and unitary cases, and the contributions of the pairings, including their interpretation as squared norms, when orthogonalizing | 6 |
| `coordinates.py` | Computes integrals of the coordinates with the Weingarten formula, and checks the moments of $`u_{11}`$ for $`O_N`$ and $`Sp_N`$, the case of $`SU_2`$, and the asymptotic behavior in the free case | 8 |
| `classical.py` | Computes the dimensions of the fixed point spaces of order 2 and 4 of the groups $`H_N`$ and $`SU_2\wr S_m`$, and compares them with those of $`O_N`$ and $`Sp_N`$ | 10 |
| `wreath.py` | Constructs the vectors associated to the decorated partitions, and checks that they are fixed by $`SU_2\wr S_m`$, along with their Gram matrix, the determinant and its contributions, the moments of the main character, and the first orthogonal polynomials of the limiting law | 11 |

## Running the code

The programs need Python 3 and NumPy. Each program, except for the tools in `partitions.py`, runs with no arguments, and prints its checks:

```
python3 twist.py
python3 symplectic.py
python3 axioms.py
python3 matrices.py
python3 gram.py
python3 coordinates.py
python3 classical.py
python3 wreath.py
```

Most programs take a few seconds, and `axioms.py`, `classical.py` take about 20 seconds each.
