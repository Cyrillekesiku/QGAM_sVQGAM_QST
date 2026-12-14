"""Rank of the parameter-to-function map at the fitted parameters (the hypothesis of
proposition 4), for every smoother of every fitted sVQ-GAM ensemble member (France and Slovenia, external validation,
both protocols). The Jacobian of the 2K+1 real Fourier coordinates of each smoother with respect to its 30 parameters
is computed by automatic differentiation from the 2K+1 node evaluations of theorem 2.

Output: results/interpretation/fitted_jacobian_rank.csv (one row per smoother) and a printed summary.
"""
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.analysis import load_vqgam  # noqa: E402
from src.data import DATASETS, EXTERNAL  # noqa: E402
from src.qsim import reupload_circuit, z_expect, RT  # noqa: E402

FR = ["low", "mid", "high", "slovenska_bistrica", "podravje"]


def coeffs(theta, w, N, L):
    K = N * L
    n = 2 * K + 1
    u = 2 * math.pi * torch.arange(n, dtype=RT) / n
    th = theta.unsqueeze(0).repeat(n, 1, 1, 1)
    f = z_expect(reupload_circuit(u, th, N, L), N) @ w
    c = torch.fft.fft(f.to(torch.complex128)) / n
    return torch.cat([c[:1].real, c[1:K + 1].real, c[1:K + 1].imag])


rows = []
for ds in FR + EXTERNAL:
    for prot in ("operational", "conditional"):
        for yr in DATASETS[ds][1]:
            models, P = load_vqgam(ds, yr, prot)
            N, L = P["N"], P["L"]
            for k, m in enumerate(models):
                for j in range(P["p"]):
                    th0 = m.bank.theta[j].detach().clone()
                    w0 = m.bank.w[j].detach().clone()
                    x0 = torch.cat([th0.reshape(-1), w0])
                    J = torch.autograd.functional.jacobian(
                        lambda x: coeffs(x[:-N].reshape(th0.shape), x[-N:], N, L), x0).numpy()
                    s = np.linalg.svd(J, compute_uv=False)
                    rank = int((s > 1e-8 * s[0]).sum())
                    rows.append(dict(dataset=ds, protocol=prot, test_year=yr, member=k, smoother=j, rank=rank,
                                     bound=2 * N * L + 1, smin_over_smax=s[min(len(s), 2 * N * L + 1) - 1] / s[0]))
    print(ds, flush=True)
T = pd.DataFrame(rows)
out = ROOT / "results/interpretation/fitted_jacobian_rank.csv"
out.parent.mkdir(parents=True, exist_ok=True)
T.to_csv(out, index=False)
print(f"{len(T)} fitted smoothers; full rank in {(T['rank'] == T.bound).sum()}; "
      f"min rank {T['rank'].min()}; median s_min/s_max {T.smin_over_smax.median():.2e}; "
      f"5th percentile {T.smin_over_smax.quantile(0.05):.2e}; minimum {T.smin_over_smax.min():.2e}")
