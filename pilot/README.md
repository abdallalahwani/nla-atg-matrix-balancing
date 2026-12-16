# When matrix balancing erases a zero eigenvalue

**A numerical linear algebra project using arithmetic tensor geometry (ATG)**  
Exploratory research note · 15 December 2026

## Research question

When does sequential, power-of-two matrix balancing destroy an exactly representable similarity transformation, and can we detect and prevent the loss at modest cost?

The proposed contribution combines a controlled ATG family with exact ranks, a small example explaining intermediate underflow, and a test for whether computed scales can safely be applied. The small examples are synthetic. Practical prevalence and priority remain open.

## Start with the four-by-four example

Balancing chooses an invertible diagonal matrix S and aims to form S⁻¹AS, which has the same rank and eigenvalues as A. In exact arithmetic every intermediate similarity also preserves them. In floating point an entry may vanish partway through the updates even if it is perfectly representable both initially and at the end.

Take the small integer matrix

$$
P=\begin{pmatrix}
1&1&-1&0\\
-1&1&0&-1\\
0&0&1&1\\
1&0&0&1
\end{pmatrix},\quad
u=(0,-720,720,-60),\quad A_{ij}=P_{ij}2^{u_i-u_j}.
$$

Diagonal similarity gives A the characteristic polynomial of P, namely $x(x-1)(x^2-3x+4)$. Its rank is 3. The nonzero input exponents range from −720 to +780. Every nonzero is a normal binary64 number.

**The ATG connection.** Section 2 of [Arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex) studies shared-index cuts containing identity blocks. Its model allows $I=A+G+E$, where A has denominator dividing $2^b$, G has entries divisible by $2^q$, and E is small. Here $b=q=720$. Cancel the two large entries of A with G. Cancel the remaining off-diagonal entries with E. Then $\|E\|_F^2=2^{-120}+2^{-1320}+2\cdot 2^{-1440}$. This gives an ATG example with known rank and severe scaling. It sits outside the preprint's $b/q\to0$ regime for its main wire theorem. The more general construction in [Theory.md](Theory.md) shows why large coefficients are sometimes unavoidable.

**Mechanism.** Follow the double-precision [DGEBAL implementation](https://netlib.org/lapack/explore-html/dd/d04/dgebal_8f_source.html), particularly Fortran lines 344–403. With permutation disabled, the first row norm rounds to $2^{720}$ and the first column norm to 1. The balancing loop chooses $f=2^{360}$. Dividing the first row by f maps $A_{13}=-2^{-720}$ to $-2^{-1080}$, below half of the smallest positive binary64 subnormal. Round-to-nearest yields zero. Subsequent scalings keep that zero.

The scale exponents returned in our run were $(155,-564,872,93)$. Thus the correct final entry is $-2^{-720+872-155}=-1/8$. The returned matrix instead has zero at that position. Its characteristic polynomial is $(x-1)(x^3-3x^2+4x-1)$, so its determinant is 1. Its smallest eigenvalue magnitude is approximately 0.317672. Its smallest singular value is approximately 0.048416. The exact rank of the stored matrix is 4. Rational arithmetic establishes this independently of a numerical tolerance.

**Why this is a useful diagnostic.** A tiny normwise perturbation of the original highly nonnormal matrix can cause a large spectral change. Loss of algebraic rank alone does not establish a violation of a normwise backward error guarantee. Here we can isolate the arithmetic in the similarity transformation using exactly the same factors. GEBAL is a balancing routine, with no promise to be a rank estimator.

## A safeguard and its limitations

Keep the input available. Let the returned scale factors be $s_i=2^{k_i}$. Use integer exponent differences and compute each output directly as $\operatorname{ldexp}(A_{ij},k_j-k_i)$. Do not materialize the ratios. Reject nonfinite results and check that the opposite shifts return the original entries exactly. For binary floating point with gradual underflow and exact power-of-two factors, an exactly representable final product can be formed without the intermediate scaling loss. An entry shifted into subnormal range with lost bits will fail the round trip. The code also checks that the factors are powers of two.

This adds a pass costing $O(n^2)$ for dense data, or $O(\mathrm{nnz})$ on a stored sparse pattern. A separate copy can cost $O(n^2)$ storage if balancing overwrites the input. The verification pass costs the same order of work. The pilot disables permutations within GEBAL. A general implementation has to handle permutations, active submatrices and any earlier rescaling in an eigensolver. Reapplication preserves the reported similarity when representable. It cannot recover decisions the scale-selection loop would have made without earlier rounding. Timing and comparisons with other robust scaling methods remain research tasks.

## Results from the included scripts

The four-dimensional tests use the 24 possible joint row and column permutations of each matrix. These are orderings of a single example per family and precision. Count them as dependent stress tests. The graph example starts from the row Laplacian of a strongly connected directed graph, then applies an extreme diagonal similarity. The exact zero eigenvalue follows from zero row sums before scaling.

| Test | Cases | Exact rank changed by GEBAL | Rank estimates disagree with input after GEBAL, SVD / pivoted QR | Disagreements after one-pass reapplication, SVD / pivoted QR |
|---|---:|---:|---:|---:|
| ATG, binary64 | 24 | 6 | 6 / 6 | 0 / 0 |
| ATG, binary32 | 24 | 6 | 6 / 6 | 0 / 0 |
| Scaled graph Laplacian, binary64 | 24 | 12 | 12 / 12 | 0 / 0 |
| Scaled graph Laplacian, binary32 | 24 | 12 | 12 / 12 | 0 / 0 |
| Selected ATG families, binary32 | 1,200 | 253 | 91 / 91 | 0 / 0 |

For the final row we selected 12 parameter triples after exploring the phenomenon and tested 100 seeded permutations per triple. The exact-rank counts come from undoing the known similarities and using exact rational rank on the result. The 253 cases include some for which the numerical estimates still returned the intended rank. The rates cannot estimate prevalence in routine workloads.

A separate broad sweep covered every $2\le n\le24$, every $1\le r<n$ and $g\in\{2,4,8,12\}$. All 1,104 constructions passed exact checks. For binary64, raw SVD and pivoted QR recovered the algebraic rank in 787/1,104 examples each. Both recovered it in all 1,104 cases after ordinary balancing. For the 856 binary32 inputs with maximum exponent magnitude at most 120, the raw counts were 496 and 497. After standard balancing both counts were 856, although one output had changed exact rank. The deliberately chosen 4×4 and 9×9 binary64 failures reach beyond that sweep's exponent range. Numerical rank depends on units and tolerance. The counts here measure agreement with algebraic rank under a specified threshold, not the general accuracy of an SVD implementation.

## Reproduction

Use Python 3.10 or newer with NumPy, SciPy and SymPy. The recorded run used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and SymPy 1.14.0 on Linux x86-64. Run from the unpacked folder.

~~~bash
export OPENBLAS_NUM_THREADS=1
python four.py
python reproduce.py
python pilot.py
python stress.py
~~~

- `four.py` enumerates orderings for both 4×4 families. `four.txt` records the results.
- `reproduce.py` also contains the 9×9 example with rank 5 changing to 6. It defines the protected scaling routine `reapply`. See `reproduce.txt`.
- `pilot.py` constructs the general family, verifies dyadic ranks exactly and compares SVD and column-pivoted QR. See `results.csv` and `run.txt`. The support-based scaling is a structure-aware control. It assumes consistent binary exponents along the support graph.
- `stress.py` tests selected larger binary32 cases. See `stress.csv`.
- The optional flag `--system-lapack` on the first two commands calls a second library only on a compatible x86-64 Linux system with the specified LP64 gfortran ABI. Both our SciPy OpenBLAS build and a separately loaded system LAPACK library reported 3.12.0 via ILAVER. Both reproduced the double-precision results. These are two builds of the same algorithm. Differences in subnormal handling, library versions or update order can change results.

SVD counts values above $n\,u\,\sigma_1$. Pivoted QR uses $n\,u\,|R_{11}|$ on the absolute diagonal, with u equal to the dtype's machine epsilon. These definitions are held fixed across the tests.

## Course project and publication test

The computational problem is preserving an eigensystem during preprocessing. The four-dimensional example illustrates the arithmetic failure, the safeguard, and its limitations. The general rank bound is an optional supporting result.

A stronger paper needs a predictive criterion for when the iteration will erase an entry, a comparison to range-limited and logarithmic balancing, runtime and memory measurements, and independently chosen input families. Test unmodified engineering matrices first and report their results separately from synthetic changes of units. If the discrepancy requires contrived exponents and existing safeguards cover it at comparable cost, the evidence supports a numerical counterexample or software regression test. Broader impact would still require evidence.

## Priority check

- [OpenAI, Arithmetic tensor geometry, 11 December 2026](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/README.md) supplies the rank model and a rank-one construction.
- [Willy Nilsson, Rank with unrestricted divisible errors, 13 December 2026](https://certxiv.org/pdf/certxiv:2612.00081v1.pdf) treats unconstrained corrections and limiting approximation errors. A general unrestricted rank claim would overlap that work.
- [Vaddi and Rajan, 2016](https://arxiv.org/abs/1605.08998) give coding matrices with adjacent independence. This ingredient in the construction has prior art.
- [James, Langou and Lowery](https://arxiv.org/abs/1401.5766) study losses in balancing, including effects on eigenvectors and conditioning. [Sima and Benner](https://cscproxy.mpi-magdeburg.mpg.de/mpcsc/benner/pub/ICSTCC16_0073_FI.pdf) study control over the range of balancing factors. [Demmel et al.](https://www.sciencedirect.com/science/article/pii/S0024379599001342) provide context on accurate SVD for scaled matrices.
- [LAPACK source](https://netlib.org/lapack/explore-html/dd/d04/dgebal_8f_source.html) and [SciPy documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.matrix_balance.html) specify the baseline.

The priority search did not locate the same ATG construction and representable-endpoint rank failure. General underflow, scaling by powers of two, and pitfalls in balancing are established topics. No independent review has established priority for the example or the accompanying bound.
