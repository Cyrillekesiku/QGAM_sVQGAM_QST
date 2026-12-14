"""
Predictive uncertainty that includes the selection of the smoothing parameter.

The benchmark selects lambda by forward validation and plugs it in.  Here, for every French and Slovenian block,
the sVQ-GAM (node-based training, seed 0) is fitted at every lambda of the grid that the benchmark evaluated for
that block, and three predictive distributions are compared on the test year:

  plug-in      NB predictive at the lambda with the best mean validation log score (as in the benchmark);
  averaged     mixture over the grid with weights w_l ~ exp(-sum_t S_l,t) (sum of the one-step validation log
               scores, a pseudo-Bayesian model average);
  bootstrap    mixture over the grid with weights equal to the frequency with which each lambda is selected when the
               validation periods are resampled by a circular moving-block bootstrap (block 8 weeks / 3 months,
               2000 resamples), i.e. the sampling distribution of the selected lambda.

Usage: python scripts/lambda_uncertainty.py <protocol> <dataset> [...]   then   ... summary
Outputs: results/lambda_uncertainty/{blocks,predictions}_<protocol>_<dataset>.csv, summary.csv
"""
import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.sensitivity import (Block, fit_arp, forecast_arp, cond_rows, validation_scores, score_draws,
                          residual_diagnostics, block_bootstrap_ratio)
from src.metrics import nb_samples
from src.data import get_dataset

OUT = ROOT / "results/lambda_uncertainty"
OUT.mkdir(parents=True, exist_ok=True)
N_DRAWS, B_SEL = 4000, 2000
FR = ["low", "mid", "high", "slovenska_bistrica", "podravje"]


def mixture_draws(MU, AL, w, rng):
    k = rng.multinomial(N_DRAWS, w)
    parts = [nb_samples(MU[i][None], np.array([AL[i]]), n=int(k[i]), rng=rng) for i in range(len(w)) if k[i] > 0]
    S = np.concatenate(parts, 1)
    return S[:, rng.permutation(S.shape[1])]


def run(protocol, name):
    rows, preds = [], []
    for year in get_dataset(name, protocol)["years"]:
        B = Block(name, year, protocol)
        P = pickle.load(open(ROOT / f"results/models/{protocol}/vqgam_{name}_{year}.pkl", "rb"))
        grid = sorted(P["lam_scores"])
        V, MU, AL = [], [], []
        for lam in grid:
            V.append(validation_scores(B, lam))
            m = fit_arp(B.Ztr, B.Ltr, B.Dtr["O"], B.Dtr["y"], B.doms, lam)
            mu, a = forecast_arp(m, *cond_rows(B, 1))
            MU.append(mu); AL.append(a)
        V = np.array(V); MU = np.array(MU); AL = np.array(AL)
        mean_v = V.mean(1)
        i_hat = int(np.argmin(mean_v))
        w_avg = np.exp(-(V.sum(1) - V.sum(1).min())); w_avg /= w_avg.sum()
        rng = np.random.default_rng([34, year])
        n, blk = V.shape[1], (8 if B.kind == "mort" else 3)
        nb = int(np.ceil(n / blk))
        starts = rng.integers(0, n, size=(B_SEL, nb))
        idx = (starts[:, :, None] + np.arange(blk)).reshape(B_SEL, -1)[:, :n] % n
        sel = np.argmin(V[:, idx].mean(2), 0)
        w_bs = np.bincount(sel, minlength=len(grid)) / B_SEL
        for method, w in [("plug-in", np.eye(len(grid))[i_hat]), ("averaged", w_avg), ("bootstrap", w_bs)]:
            S = B.to_outcome(mixture_draws(MU, AL, w, rng))
            sc = score_draws(B.y_te, S, rng, B.kind == "mort")
            preds.append(pd.DataFrame(dict(protocol=protocol, dataset=name, test_year=year, method=method,
                                           date=pd.to_datetime(B.Dte["date"]).strftime("%Y-%m-%d"), y=B.y_te, **sc)))
            rows.append(dict(protocol=protocol, dataset=name, test_year=year, method=method, n_grid=len(grid),
                             lam_benchmark=P["lam"], lam_selected=grid[i_hat],
                             w_max=float(w.max()), lam_wmean_log10=float(np.sum(w * np.log10(grid))),
                             CRPS=sc["crps"].mean(), Cov95=np.mean((B.y_te >= sc["lo95"]) & (B.y_te <= sc["hi95"])),
                             Cov50=np.mean((B.y_te >= sc["lo50"]) & (B.y_te <= sc["hi50"])),
                             Width95=np.mean(sc["hi95"] - sc["lo95"])))
        print(name, year, protocol, "grid", grid, "selected", grid[i_hat], "benchmark", P["lam"],
              "w_avg", np.round(w_avg, 2), "w_bs", np.round(w_bs, 2), flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"blocks_{protocol}_{name}.csv", index=False)
    pd.concat(preds).to_csv(OUT / f"predictions_{protocol}_{name}.csv", index=False)


def summary():
    rows = []
    rng = np.random.default_rng(341)
    for protocol in ["operational", "conditional"]:
        for d in FR:
            f = OUT / f"predictions_{protocol}_{d}.csv"
            if not f.exists():
                continue
            P = pd.read_csv(f)
            ref = P[P.method == "plug-in"].sort_values("date")
            for meth in ["plug-in", "averaged", "bootstrap"]:
                o = P[P.method == meth].sort_values("date")
                est, ci95, ci90 = block_bootstrap_ratio(o.crps.values, ref.crps.values, 8 if d in FR[:3] else 3, rng)
                diag = residual_diagnostics(o.pit.values, d in FR[:3])
                rows.append(dict(protocol=protocol, dataset=d, method=meth, n=len(o), CRPS=o.crps.mean(),
                                 rel_CRPS_vs_plugin=est, ci95_lo=ci95[0], ci95_hi=ci95[1],
                                 Cov95=np.mean((o.y >= o.lo95) & (o.y <= o.hi95)),
                                 Cov50=np.mean((o.y >= o.lo50) & (o.y <= o.hi50)),
                                 Width95=np.mean(o.hi95 - o.lo95), **diag))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "summary.csv", index=False)
    print(T.round(3).to_string())
    Bk = pd.concat([pd.read_csv(f) for f in OUT.glob("blocks_*_*.csv") if f.name != "blocks_all.csv"])
    Bk.to_csv(OUT / "blocks_all.csv", index=False)
    print("selected = benchmark lambda in", int((Bk[Bk.method == "plug-in"].lam_selected ==
                                                Bk[Bk.method == "plug-in"].lam_benchmark).sum()), "of",
          int((Bk.method == "plug-in").sum()), "blocks")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        for nm in sys.argv[2:]:
            run(sys.argv[1], nm)
