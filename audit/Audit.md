# Decision on the ATG matrix balancing project

**15 December 2026 · Pass for a high-impact research project.** The example is worth keeping as a regression test and a short course demonstration. The evidence for a new balancing algorithm or substantial practical benefit is weak.

## What changed the decision

1. **Prior art.** [PureGebal issue 23, section 3](https://github.com/SciML/PureGebal.jl/issues/23) documented an intermediate underflow in forward balancing on 14 November 2026. I reproduced the determinant shift from approximately 1e−200 to 1e−220 in LAPACK. [Issue 24](https://github.com/SciML/PureGebal.jl/issues/24) proposed per-entry scaling with the combined binary exponent for the reverse transformation. The reports are labelled AI-generated. The distinction between the two directions matters. Neither report establishes the exact 4×4 example or its spectral consequence. They establish public disclosure of the main mechanism and closely related remedy.
2. **Simpler counterexamples.** Replacing the numbers in the 3×3 example with signed powers of two changes rank from 2 to 3. A separate 2×2 rank-one example changes rank to 2. In the 2×2 example the row entries have exponents (−600, 600) and (−900, 300), all positive in sign. The products on the two diagonals are both 2⁻³⁰⁰. The computed matrix loses its first diagonal entry. The exact determinant becomes −2⁻³⁰⁰. This is a tiny effect compared with the 4×4 example, which still has educational value. ATG supplies a family of stress cases. The rank failure can be exhibited with elementary scaling.
3. **No observed benefit in the control sample.** With normal input units, every tested output matched the matrix implied by LAPACK's permutation and scaling. The 69 distinct matrices include 14 [SLICOT benchmark](https://www.slicot.org/20-site/126-benchmark-examples-for-model-reduction) matrices and 55 additional [COMPlib](https://www.compleib.de/) matrices. I selected available SLICOT files and directly readable state-matrix data from COMPlib 1.1, including some test examples. I removed duplicate matrices by numerical content. Four SLICOT files could not be retrieved. The sample covers state matrices only, including the A part of some descriptor systems. This checks GEBAL, not the full generalized eigenproblem. It is a convenience sample, not an estimate of production incidence.
4. **An ordinary baseline ties the proposed safeguard.** Of 1,200 selected single-precision tests, GEBAL's stored matrix changed exact rank in 253. The SVD and column-pivoted QR rank estimates disagreed with the input rank on 91 tests each. Reapplying the single-precision scales once and, separately, balancing in double precision then casting back each reduced both counts to zero. The promoted baseline chose different scale factors on 1,151 cases. This comparison tests correctness only. No speed, memory or GPU advantage was measured.
5. **A natural example with a better established solution.** Of 126 single-precision Legendre monomial companion matrices of degrees 2–127, seven had at least one altered entry using default permutation and scaling. The seven even degrees were 114 through 126. No rank changed. For those seven cases the median root RMS error was 0.504395 after ordinary balancing and 0.504107 after direct reapplication. Using the [symmetric Legendre companion](https://numpy.org/doc/stable/reference/generated/numpy.polynomial.legendre.legcompanion.html) and the symmetric tridiagonal solver gave about 1.05e−7. This last comparison is a task-level alternative which avoids the ill-conditioned monomial representation. It isolates the lack of a useful downstream advantage. The medians do not imply that balancing caused most of the error. Root matching used minimum total squared complex distance to double-precision Gauss–Legendre nodes. The separate five-family sweep disabled permutations. Its counts differ from the default test.

## What was actually checked

- The 4×4 and 9×9 examples and the original stress table reproduced. Both tested builds reported LAPACK 3.12.0. The 4×4 output of the balancing routine has smallest eigenvalue magnitude 0.317672, whereas the original and protected matrices have a zero eigenvalue in exact arithmetic. The value 0.317672 describes the balanced output. Calling SciPy's general eigenvalue driver directly on the original extreme input gives a different, also inaccurate result. [DGEEV](https://www.netlib.org/lapack/explore-html/d9/d28/dgeev_8f_source.html) can globally rescale before [DGEBAL](https://netlib.org/lapack/explore-html/dd/d04/dgebal_8f_source.html). Reapplying GEBAL factors alone cannot guarantee end-to-end accuracy.
- In each precision, GEBAL applied nontrivial diagonal scaling on 45 of 69 control matrices with permutation enabled and 47 of 69 with it disabled. The largest absolute net scale change on a nonzero entry was 21 binary exponent steps. The 276 runs are dependent tests of 69 inputs. No additional unit changes were applied. The entry comparisons use the input after casting to the tested precision. They include checking the nonzero support and round-trip representability.
- The broader topic has active applications and established research, including [James, Langou and Lowery](https://arxiv.org/abs/1401.5766) and [Sima and Benner](https://cscproxy.mpi-magdeburg.mpg.de/mpcsc/benner/pub/ICSTCC16_0073_FI.pdf). There is evidence for reliability work on extreme scales in the [Julia package](https://github.com/SciML/PureGebal.jl/pull/27), with different failure modes. I found no comparable evidence that this specific forward rank failure is common in production.
- The optional bound on correction size in the earlier pilot is a separate mathematical claim. This audit does not establish priority for that bound or any tensor-network theorem. [ATG](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/README.md) and [Nilsson's note](https://certxiv.org/pdf/certxiv:2612.00081v1.pdf) study arithmetic rank constraints.

## Reproduction

Run from the unpacked audit directory with Python, NumPy, SciPy and SymPy. Recorded versions were Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and SymPy 1.14.0. The original scripts needed by the audit are in ATG-rank. Plain text logs and CSVs are included. The optional system LAPACK switch in baseline.py is intended only for a compatible x86-64 Linux LP64 gfortran ABI.

~~~bash
export OPENBLAS_NUM_THREADS=1
python baseline.py
python polynomials.py
python legendre.py
~~~

To repeat the control tests, download the public inputs separately. The optional downloader verifies Git blob IDs. The audit used the same blobs obtained via the GitHub connector. The direct network path of the downloader was not tested here. The largest dense case requires a few GB of available memory. Use an otherwise empty directory for the MAT files.

~~~bash
python data.py --download
python checks.py
python controls.py
~~~

The two control CSVs contain one row per precision and permutation setting. The column named invertible indicates exact recovery after undoing the binary exponent shifts, not matrix nonsingularity. The log controls.log records duplicate removal. Source locations and checksums are in sources.csv. Third-party datasets are not redistributed.
