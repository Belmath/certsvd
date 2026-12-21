"""E2 supplement: certificate ratios over a long run (many moves per atom)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from certsvd import CertifiedSVD, LJBlockStream

m = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
for seed in (0, 1):
    st = LJBlockStream(m, m, seed, gap_ratio=1.0)
    s = np.linalg.svd(st.A, compute_uv=False)
    k = next(r for r in range(1, m) if np.sqrt(np.sum(s[r:]**2)) <= 1e-3 * np.linalg.norm(s))
    cs = CertifiedSVD(st.A.copy(), rank=k, ells=(k, 2 * k))
    print(f"seed {seed}, m={m}, k={k}")
    print(f"{'moves/atom':>10} {'B/eps':>8} {'H_k/eps':>8} {'H_2k/eps':>9} {'low_2k/eps':>11}")
    for t in range(1, steps + 1):
        cs.update(*st.next())
        if t % (steps // 8) == 0:
            eps = np.linalg.norm(st.A - cs.approx()); c = cs.certificates()
            print(f"{t/(2*m):10.1f} {c['summed']/eps:8.2f} {c[f'H{k}']/eps:8.3f} "
                  f"{c[f'H{2*k}']/eps:9.3f} {c[f'low{2*k}']/eps:11.3f}", flush=True)
