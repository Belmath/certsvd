#!/usr/bin/env bash
# Reproduce every table and figure of the paper (about 1.5 hours on 2 cores).
# Results go to results/, figures to figures/. Run from the repository root.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results figures
python -m pytest -q                                              # 22 tests
python experiments/e2_tightness.py                               # Table 1
python experiments/summarize_e2.py
python experiments/e2_long.py 1000 20000 | tee results/e2_long_1000.txt
python experiments/make_figures.py                               # Figures 1-2
python experiments/e3v_adaptive.py                               # Table 2
python experiments/e5v_timing.py                                 # Table 3 (timing: run on an idle machine)
python experiments/e1_drift.py                                   # Section 8.5
python experiments/e4_compression.py                             # Table 4
python experiments/e6_other_problems.py                          # Section 8.7, Table 5
python experiments/e7_geometry.py                                # Table 6
python experiments/e9_validated_fast.py a                        # Table 7 (double-precision validated)
python experiments/e8_validated.py                               # Table 7 (ball arithmetic; needs python-flint)
python experiments/check_patch_gram.py 100                       # Remark 6.7
