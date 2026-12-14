"""
Training cost: circuit executions that a quantum processor would need (parameter-shift
gradients, exact penalty, centring, forecasts), measured simulation wall time, and classical wall time.

Counting rules (per training run with M training periods, p smoothers, n_theta = 3N(L+1) rotation
angles per smoother, E epochs):
  forward evaluations / epoch      p (M + 2K + 1)                    (likelihood + exact penalty)
  parameter-shift evaluations      2 n_theta per forward evaluation  (two-term rule for every Pauli rotation;
                                                                      readout weights need no extra circuits)
  centring + forecasts              p (M + T_test)
Total for one benchmark block = lambda grid (|Lambda| runs of E_val epochs on M - V points)
                                + seed ensemble (S runs of E epochs on M points).
"""
import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/cost"
OUT.mkdir(parents=True, exist_ok=True)

N, L, K = 3, 2, 6
NTH = 3 * N * (L + 1)
LAMBDAS, E_VAL, E, SEEDS = 6, 400, 700, 5
SHOTS = 4096


def vqgam_circuits(M, V, T, p, n_lam=LAMBDAS):
    per_epoch = lambda m: p * (m + 2 * K + 1) * (1 + 2 * NTH)
    grid = n_lam * E_VAL * per_epoch(M - V)
    ens = SEEDS * E * per_epoch(M)
    infer = SEEDS * p * (M + T + 1)
    return grid + ens + infer


def vqgam0_circuits(M, T, p):
    """unpenalized VQ-GAM: no lambda search and no penalty evaluations"""
    return SEEDS * E * p * M * (1 + 2 * NTH) + SEEDS * p * (M + T + 1)


def qnn_circuits(M, T, nq, Lq=3, epochs=300, seeds=3):
    nth = 3 * nq * (Lq + 1)
    return seeds * epochs * M * (1 + 2 * nth) + seeds * (M + T)


def qkrr_circuits(M, T, n_gamma=4):
    return n_gamma * (M * (M - 1) // 2 + T * M)


def naive_circuits(M, T, p, nfev=4000, seeds=3):
    return seeds * nfev * p * M + seeds * p * T


def main():
    rows = []
    for prot in ["operational", "conditional"]:
        Ms = []
        for d in ["low", "mid", "high", "slovenska_bistrica", "podravje"]:
            f = ROOT / f"results/benchmark/{prot}/metrics_{d}.csv"
            if f.exists():
                Ms.append(pd.read_csv(f))
        if not Ms:
            continue
        M = pd.concat(Ms)
        M = M[~M.model.str.contains("_seed")]
        for (d, y), g in M.groupby(["dataset", "test_year"]):
            n_tr, n_te = int(g.n_train.iloc[0]), int(g.n_test.iloc[0])
            V = 26 if d in ("low", "mid", "high") else 12
            p = 5 if d in ("low", "mid", "high") else 3
            pk = ROOT / f"results/models/{prot}/vqgam_{d}_{y}.pkl"
            n_lam = len(pickle.load(open(pk, "rb"))["lam_scores"]) if pk.exists() else LAMBDAS
            for _, r in g.iterrows():
                circ = {"sVQ-GAM": vqgam_circuits(n_tr, V, n_te, p, n_lam),
                        "VQ-GAM (λ = 0)": vqgam0_circuits(n_tr, n_te, p),
                        "QNN": qnn_circuits(n_tr, n_te, p + 1),
                        "Quantum kernel (QKRR)": qkrr_circuits(n_tr, n_te),
                        "Naive VQ-GAM": naive_circuits(n_tr, n_te, p + 2)}.get(r.model, np.nan)
                rows.append(dict(protocol=prot, dataset=d, test_year=y, model=r.model, n_train=n_tr,
                                 train_seconds=r.train_seconds, circuit_executions=circ,
                                 shots_at_4096=circ * SHOTS if np.isfinite(circ) else np.nan))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "cost_by_block.csv", index=False)
    S = T.groupby("model").agg(train_seconds_median=("train_seconds", "median"),
                               train_seconds_max=("train_seconds", "max"),
                               circuits_median=("circuit_executions", "median")).sort_values("train_seconds_median")
    S.to_csv(OUT / "cost_summary.csv")
    print(S.to_string())


if __name__ == "__main__":
    main()
