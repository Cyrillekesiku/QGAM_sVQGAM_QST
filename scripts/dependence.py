"""
Higher-order autoregressive working-residual terms.

The main sVQ-GAM carries short-term persistence with a first-order autoregression of the log-scale working
residual.  Here the same model is refitted with second- and third-order terms (eta_t = s_t + sum_k phi_k r_{t-k}),
with the smoothing parameter of the benchmark, five initializations and node-based training, on every French and
Slovenian block.  The one-step forecasts are scored as in the benchmark, and residual dependence is assessed with
Ljung-Box tests (lags 4 and 8 weeks, 3 and 6 months) and lag-one autocorrelations of randomized quantile residuals.

Usage: python scripts/dependence.py <protocol> <dataset> [...]   then   ... summary
Outputs: results/dependence/predictions_<protocol>_<dataset>.csv, results/dependence/summary.csv
"""
import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.data import get_dataset
from src.metrics import nb_samples
from src.sensitivity import Block, fit_arp, forecast_arp, cond_rows, score_draws, residual_diagnostics, block_bootstrap_ratio

OUT = ROOT / "results/dependence"
OUT.mkdir(parents=True, exist_ok=True)
FR = ["low", "mid", "high", "slovenska_bistrica", "podravje"]
ORDERS, SEEDS, N_DRAWS = [2, 3], [0, 1, 2, 3, 4], 4000


def run(protocol, name):
    preds, phis = [], []
    for year in get_dataset(name, protocol)["years"]:
        B = Block(name, year, protocol)
        lam = pickle.load(open(ROOT / f"results/models/{protocol}/vqgam_{name}_{year}.pkl", "rb"))["lam"]
        for order in ORDERS:
            MU, AL = [], []
            for sd in SEEDS:
                m = fit_arp(B.Ztr, B.Ltr, B.Dtr["O"], B.Dtr["y"], B.doms, lam, order=order, seed=sd)
                mu, a = forecast_arp(m, *cond_rows(B, order))
                MU.append(mu); AL.append(a)
                phis.append(dict(protocol=protocol, dataset=name, test_year=year, order=order, seed=sd,
                                 **{f"phi{k + 1}": float(v) for k, v in enumerate(m.phis.detach().numpy())}))
            rng = np.random.default_rng([36, year, order])
            S = B.to_outcome(nb_samples(np.array(MU), np.array(AL), n=N_DRAWS, rng=rng))
            sc = score_draws(B.y_te, S, rng, B.kind == "mort")
            preds.append(pd.DataFrame(dict(protocol=protocol, dataset=name, test_year=year, model=f"AR({order})",
                                           date=pd.to_datetime(B.Dte["date"]).strftime("%Y-%m-%d"), y=B.y_te, **sc)))
            print(protocol, name, year, order, round(sc["crps"].mean(), 4), flush=True)
    pd.concat(preds).to_csv(OUT / f"predictions_{protocol}_{name}.csv", index=False)
    pd.DataFrame(phis).to_csv(OUT / f"phi_{protocol}_{name}.csv", index=False)


def summary():
    rows = []
    rng = np.random.default_rng(361)
    for protocol in ["operational", "conditional"]:
        for d in FR:
            f = OUT / f"predictions_{protocol}_{d}.csv"
            if not f.exists():
                continue
            H = pd.read_csv(f)
            Pb = pd.read_csv(ROOT / f"results/benchmark/{protocol}/predictions_{d}.csv")
            ref = Pb[Pb.model == "sVQ-GAM"].sort_values("date").reset_index(drop=True)
            blk = 8 if d in FR[:3] else 3
            for lab, o in [("AR(1)", ref)] + [(f"AR({k})", H[H.model == f"AR({k})"].sort_values("date")
                                               .reset_index(drop=True)) for k in ORDERS]:
                e, c, _ = block_bootstrap_ratio(o.crps.values, ref.crps.values, blk, rng)
                rows.append(dict(protocol=protocol, dataset=d, model=lab, CRPS=o.crps.mean(), rel_vs_ar1=e,
                                 ci95_lo=c[0], ci95_hi=c[1], Cov95=np.mean((o.y >= o.lo95) & (o.y <= o.hi95)),
                                 Cov50=np.mean((o.y >= o.lo50) & (o.y <= o.hi50)),
                                 **residual_diagnostics(o.pit.values, blk == 8)))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "summary.csv", index=False)
    print(T.round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        for nm in sys.argv[2:]:
            run(sys.argv[1], nm)
