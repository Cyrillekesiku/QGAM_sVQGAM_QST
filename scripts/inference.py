"""
Statistical inference on forecast scores (per dataset and protocol).

Unit of analysis.  For each dataset the out-of-sample forecasts of consecutive test years form one
contiguous, chronologically ordered series (156 weeks per French stratum, 36 and 24 months for the
two Slovenian regions).  All tests are run separately for each dataset and protocol; nothing is
pooled across datasets except the descriptive Friedman ranking.

  1. Diebold-Mariano tests (squared error, absolute error, CRPS) with a Newey-West (Bartlett) HAC
     variance, lag l = floor(4 (n/100)^(2/9)), Harvey-Leybourne-Newbold small-sample correction
     and Student-t reference; Holm adjustment over the comparators within each dataset x loss.
  2. Circular moving-block bootstrap (block 8 weeks / 3 months, B = 5000) of the relative difference
     in mean score, 100 (mean_A / mean_B - 1), with 95% percentile intervals.
  3. Equivalence of the sVQ-GAM and each classical twin (two one-sided tests via the 90% bootstrap
     interval) with a margin of +-5% relative MAE / CRPS fixed before the analysis.
  4. Calibration and residual dependence: PIT uniformity (Kolmogorov-Smirnov) and Ljung-Box tests
     on randomized-quantile residuals Phi^-1(PIT).
  5. Descriptive Friedman test and Nemenyi critical difference on CRPS ranks over the 14 blocks.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DS = ["low", "mid", "high", "slovenska_bistrica", "podravje"]
WEEKLY = {"low", "mid", "high"}
BASE = ROOT / "results"
if "--external" in sys.argv:              # external validation: England and Wales regions and Chicago
    from src.data import EXTERNAL
    DS, WEEKLY, BASE = list(EXTERNAL), set(EXTERNAL), ROOT / "results/external"
    sys.argv.remove("--external")
REF = "sVQ-GAM"
TWINS = ["Fourier-GAM", "P-spline GAM"]
CONTROLS = ["Fourier-GAM (λ = 0)"]
MARGIN = 5.0
B_BOOT = 5000


def available(protocol):
    """Datasets with result files (all of them once the benchmark is complete)."""
    return [d for d in DS if (BASE / f"benchmark/{protocol}/predictions_{d}.csv").exists()]


def load(protocol):
    P = pd.concat([pd.read_csv(BASE / f"benchmark/{protocol}/predictions_{d}.csv") for d in available(protocol)])
    M = pd.concat([pd.read_csv(BASE / f"benchmark/{protocol}/metrics_{d}.csv") for d in available(protocol)])
    # analysis-only controls (quantum_specificity.py) are not part of the benchmark
    P, M = P[~P.model.isin(CONTROLS)], M[~M.model.isin(CONTROLS)]
    return P, M


def hac_dm(d, h=1):
    d = np.asarray(d, float)
    n = len(d)
    lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    dc = d - d.mean()
    g0 = np.dot(dc, dc) / n
    var = g0 + 2 * sum((1 - k / (lag + 1)) * np.dot(dc[k:], dc[:-k]) / n for k in range(1, lag + 1))
    if var <= 0:
        return np.nan, np.nan, lag
    dm = d.mean() / np.sqrt(var / n)
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return hln, 2 * stats.t.sf(abs(hln), df=n - 1), lag


def block_bootstrap_ratio(a, b, block, rng, B=B_BOOT):
    """Circular moving-block bootstrap of 100 (mean a / mean b - 1) for paired series a, b."""
    n = len(a)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n] % n
    r = 100 * (a[idx].mean(1) / b[idx].mean(1) - 1)
    return 100 * (a.mean() / b.mean() - 1), np.percentile(r, [2.5, 97.5]), np.percentile(r, [5, 95])


def run(protocol):
    P, M = load(protocol)
    rng = np.random.default_rng(11)
    models = [m for m in P.model.unique()]
    dm_rows, bs_rows, cal_rows = [], [], []
    for d in available(protocol):
        g = P[P.dataset == d]
        ref = g[g.model == REF].sort_values("date").reset_index(drop=True)
        block = 8 if d in WEEKLY else 3
        for loss in ["squared", "absolute", "crps"]:
            tmp = []
            for m in models:
                if m == REF:
                    continue
                o = g[g.model == m].sort_values("date").reset_index(drop=True)
                assert (o.date.values == ref.date.values).all()
                if loss == "squared":
                    la, lb = (ref.y - ref["mean"]) ** 2, (o.y - o["mean"]) ** 2
                elif loss == "absolute":
                    la, lb = (ref.y - ref["mean"]).abs(), (o.y - o["mean"]).abs()
                else:
                    la, lb = ref.crps, o.crps
                st, p, lag = hac_dm(la.values - lb.values)
                tmp.append(dict(protocol=protocol, dataset=d, loss=loss, comparator=m, n=len(la), hac_lag=lag,
                                DM_HLN=st, p_value=p, mean_loss_ref=la.mean(), mean_loss_cmp=lb.mean()))
                if loss in ("absolute", "crps"):
                    est, ci95, ci90 = block_bootstrap_ratio(la.values, lb.values, block, rng)
                    bs_rows.append(dict(protocol=protocol, dataset=d, score="MAE" if loss == "absolute" else "CRPS",
                                        comparator=m, rel_diff_pct=est, ci95_lo=ci95[0], ci95_hi=ci95[1],
                                        ci90_lo=ci90[0], ci90_hi=ci90[1], block=block,
                                        equivalent_5pct=(m in TWINS) and (ci90[0] > -MARGIN) and (ci90[1] < MARGIN)))
            T = pd.DataFrame(tmp)
            T["p_holm"] = multipletests(T.p_value.fillna(1), method="holm")[1]
            dm_rows.append(T)
        # calibration / residual dependence for selected models
        for m in [REF, "VQ-GAM (λ = 0)"] + TWINS + ["NB-GLM (Serfling)", "ARIMAX-DHR", "LSTM", "QNN", "Naive VQ-GAM"]:
            o = g[g.model == m].sort_values("date")
            pit = np.clip(o.pit.values, 1e-6, 1 - 1e-6)
            z = stats.norm.ppf(pit)
            lags = [4, 8] if d in WEEKLY else [3, 6]
            lb = acorr_ljungbox(z, lags=lags, return_df=True)
            cal_rows.append(dict(protocol=protocol, dataset=d, model=m, n=len(pit),
                                 KS_PIT=stats.kstest(pit, "uniform").statistic, KS_p=stats.kstest(pit, "uniform").pvalue,
                                 LB_stat_l1=lb.lb_stat.iloc[0], LB_p_l1=lb.lb_pvalue.iloc[0], LB_lag1=lags[0],
                                 LB_stat_l2=lb.lb_stat.iloc[1], LB_p_l2=lb.lb_pvalue.iloc[1], LB_lag2=lags[1],
                                 resid_acf1=pd.Series(z).autocorr(1), Cov50=np.mean((o.y >= o.lo50) & (o.y <= o.hi50)),
                                 Cov95=np.mean((o.y >= o.lo95) & (o.y <= o.hi95))))
    out = BASE / f"inference/{protocol}"
    out.mkdir(parents=True, exist_ok=True)
    DM = pd.concat(dm_rows); DM.to_csv(out / "diebold_mariano_hac_holm.csv", index=False)
    BS = pd.DataFrame(bs_rows); BS.to_csv(out / "block_bootstrap_relative_differences.csv", index=False)
    CA = pd.DataFrame(cal_rows); CA.to_csv(out / "calibration_residuals.csv", index=False)
    # descriptive Friedman / Nemenyi on CRPS over dataset-year blocks
    main = M[~M.model.str.contains("_seed")]
    W = main.pivot_table(index=["dataset", "test_year"], columns="model", values="CRPS").dropna(axis=1)
    fr = stats.friedmanchisquare(*[W[c] for c in W.columns])
    k, n = W.shape[1], W.shape[0]
    q = {15: 3.391, 14: 3.354, 13: 3.313, 12: 3.268}[k]
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    R = W.rank(axis=1).mean().sort_values()
    pd.DataFrame({"mean_rank_CRPS": R}).assign(friedman_chi2=fr.statistic, friedman_p=fr.pvalue, nemenyi_CD=cd,
                                               n_blocks=n, k_models=k).to_csv(out / "friedman_nemenyi_crps.csv")
    # pooled out-of-sample table (recomputed from per-observation predictions)
    rows = []
    for (d, m), gg in P.groupby(["dataset", "model"]):
        e = gg.y - gg["mean"]
        rows.append(dict(protocol=protocol, dataset=d, model=m, n=len(gg), MAE=e.abs().mean(), RMSE=np.sqrt((e ** 2).mean()),
                         R2=1 - (e ** 2).sum() / ((gg.y - gg.y.mean()) ** 2).sum(),
                         Spearman=stats.spearmanr(gg.y, gg["mean"]).statistic,
                         MAPE=100 * (e.abs() / gg.y).mean() if d in WEEKLY else np.nan,
                         CRPS=gg.crps.mean(), Cov50=np.mean((gg.y >= gg.lo50) & (gg.y <= gg.hi50)),
                         Cov95=np.mean((gg.y >= gg.lo95) & (gg.y <= gg.hi95))))
    pd.DataFrame(rows).to_csv(out / "pooled_out_of_sample.csv", index=False)
    print(protocol, "Friedman", round(fr.statistic, 1), fr.pvalue, "CD", round(cd, 2))
    print(R.round(2).to_string())
    print(BS[BS.comparator.isin(TWINS + ["ARIMAX-DHR", "Persistence"])].round(2).to_string())


if __name__ == "__main__":
    for prot in sys.argv[1:] or ["operational", "conditional"]:
        run(prot)
