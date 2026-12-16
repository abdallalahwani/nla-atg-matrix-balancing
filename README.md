# When matrix balancing changes rank

Can an invertible diagonal change of coordinates turn a singular matrix into a nonsingular one on a computer?

The [four-dimensional example](pilot/four.py) starts with a matrix of exact rank three. An intermediate power-of-two scaling step loses a nonzero entry, and subsequent scaling cannot recover it. In the recorded double-precision example the output has exact rank four. Applying the net scales in one pass preserves the rank and characteristic polynomial.

## Reproduce the example

Use Python with NumPy, SciPy and SymPy. Run the following from the repository root.

```sh
cd pilot
OPENBLAS_NUM_THREADS=1 python four.py
```

Compare the output with [four.txt](pilot/four.txt). LAPACK implementations may choose different scales.

## How far does this extend?

The [original study](pilot/README.md) uses Arithmetic Tensor Geometry (ATG) to construct stress cases. The [derivation](pilot/Theory.md) gives the mathematical context. The [follow-up audit](audit/Audit.md) includes simpler counterexamples, a higher-precision baseline and [control results](audit/controls.csv). The same failure did not appear on the 69 distinct control matrices tested in their original units. Promoting the calculation to double precision also resolved the tested single-precision failures.

The example is useful as a regression test. The audit found insufficient evidence for a broad practical advantage. The audit includes its own copy of the scripts it imports so that its relative paths work unchanged.
