# certsvd: certified incremental truncated SVD with residual tracking

Research code for the article

> B. M. Ali, *Certified adaptive truncation for sequences of low-rank updates to a truncated SVD,
> with application to far-field Lennard–Jones interaction blocks*, submitted to Numerical Algorithms (2026).

`certsvd` keeps a truncated SVD of a matrix that changes by low-rank updates,
A_t = A_{t-1} + L_t M_t^T, and certifies the Frobenius error ||A_t - Â_t||_F without forming A_t.
Besides the classical summed-tail bound, it tracks the discarded parts in compressed form, so that
cancellation between them is seen (the *residual-tracking certificate*). A validated version encloses
every quantity rigorously in double precision.

## Installation

```bash
git clone https://github.com/<your-account>/certsvd.git
cd certsvd
pip install -r requirements.txt
python -m pytest -q          # 22 tests, about 2 s
```

## Quick example

```python
from certsvd import LJBlockStream, ValidatedSVD

st = LJBlockStream(500, 500, seed=0, gap_ratio=1.0)      # far-field LJ block, moving atoms
vs = ValidatedSVD(st.A.copy(), rank=20, ell=40)          # retained rank k, tracking rank l = 2k
for _ in range(1000):
    L, M, eta = st.next_with_error()                   # includes subtraction-rounding bound
    vs.update(L, M, eta=eta)
print(vs.certificates())     # B: summed bound, H: hybrid certificate, lower: lower bound
```

## Package

| Module | Contents | Paper |
| --- | --- | --- |
| `certsvd/core.py` | Small-core block SVD update, recompression, factored norms | Section 4 |
| `certsvd/certify.py` | `CertifiedSVD`: summed, tracked and hybrid certificates in floating point; fixed or adaptive rank; compressed updates | Sections 5, 6.1–6.2 |
| `certsvd/validated.py` | `ValidatedSVD`: rigorous double-precision certificates (structured defect bound, validated Frobenius norm, directed rounding, validated rank test); scalar error bounds only | Section 6.3, Algorithm 1 |
| `certsvd/streams.py` | Test problems: LJ and 1/r far-field blocks with moving atoms, synthetic entry-update stream, Burgers snapshots | Section 8.1 |


## Compression-error interfaces

`CertifiedSVD.update(..., E_fac=(Xe, Ye))` supports a compression error supplied in
factored form, `E = Xe @ Ye.T`, and incorporates that factorization into residual
tracking. In contrast, `ValidatedSVD.update(..., eta=...)` currently accepts only a
scalar upper bound `eta >= ||E||_F`. For the Lennard–Jones stream, use
`L, M, eta = st.next_with_error()`; this computes the subtraction-rounding bound
from the old and new row/column values. The validated path accounts for this error in its
certificates but does not retain or exploit a known factorization of `E`. Do not pass
`E_fac` to `ValidatedSVD`; factored compression-error tracking is not implemented in
the validated double-precision path.

## Reproducing the paper

`./run_all.sh` reproduces everything (about 1.5 hours on 2 cores). Individual experiments:

| Script | Reproduces | Time |
| --- | --- | --- |
| `experiments/e2_tightness.py`, `summarize_e2.py` | Table 1 | ~25 min |
| `experiments/e2_long.py 1000 20000 > results/e2_long_1000.txt`, `make_figures.py` | Figures 1–2 | ~10 min |
| `experiments/e3v_adaptive.py` | Table 2 | ~12 min |
| `experiments/e5v_timing.py` | Table 3 | ~5 min |
| `experiments/e1_drift.py` | Section 8.5 | ~2 min |
| `experiments/e4_compression.py` | Table 4 | ~3 min |
| `experiments/e6_other_problems.py` | Section 8.7, Table 5 | ~8 min |
| `experiments/e7_geometry.py` | Table 6 | ~5 min |
| `experiments/e9_validated_fast.py a` | Table 7, double-precision validated columns | ~3 min |
| `experiments/e8_validated.py` | Table 7, ball-arithmetic columns (needs `python-flint`) | ~3 min |
| `experiments/check_patch_gram.py 100` | Numbers in Remark 6.7 | <1 min |

The `results/` folder holds the outputs used in the paper, so the tables can be checked without
rerunning (`e2_checkpoints.csv.gz` is the full checkpoint log of Table 1, compressed).

Timings depend on the machine. The paper's timings were measured with single-threaded BLAS
(`OMP_NUM_THREADS=1`); Table 2 ran two jobs in parallel on a 2-core machine.

## Environment used for the paper

Python 3.13.18, NumPy 2.5.3 (OpenBLAS 0.3.34 via scipy-openblas), Matplotlib 3.11.2,
python-flint 0.9.0, Linux x86-64. All randomness comes from `numpy.random.default_rng(seed)`
with the seeds given in each script (0–4).

The rigour of `ValidatedSVD` assumes IEEE double precision with round to nearest and no underflow in
matrix products; overflow is detected. See Section 6.3 of the paper.

## License and citation

MIT License (see `LICENSE`). If you use this code, please cite the article above;
`CITATION.cff` gives the details, and GitHub shows them under "Cite this repository".

## Changes in 1.0.1

- `validated_block_update`: the rounding constants for `Un = Ub @ W` and `Vn = Vb @ Z` use the
  inner dimension of each product (the core can be rectangular).
- `ValidatedSVD`: the adaptive rank search tries every rank up to `rmax`, as in Algorithm 1
  (it used to stop after three candidates).
- `LJBlockStream.next_with_error()`: input-representation bound `gamma_1 ||fl(new - old)||_F`
  for both row and column moves. Version 1.0.0 passed the unit vector for column moves.
- The validated path accepts only a scalar error bound; the documentation now says so.
- `e8_validated.py`: eta_t = gamma_1 ||L|| ||M|| is enclosed in Arb (it was u||L|| ||M|| (1 + 1e-6)
  in double), and the recursions for B, zeta and H run on Arb upper endpoints instead of in
  double. Table 7 unchanged to the digits shown.
- `validated.py` checks at import that subnormal numbers are not flushed to zero (the
  input-difference bound and Lemma 6.9 need gradual underflow), and `input_error_bound`
  raises on an overflowed difference.
- E3, E5 and E9 rerun. Certificates unchanged; 3 of the 108 E3 runs need one fewer recompression.
