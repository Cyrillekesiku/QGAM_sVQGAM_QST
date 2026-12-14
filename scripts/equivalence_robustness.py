"""
Robustness of the equivalence between the sVQ-GAM and its Fourier twin.

For every dataset x protocol (France and Slovenia, and the external series) and the CRPS:
  1. block-length sensitivity of the circular moving-block bootstrap: fixed blocks of half, one and
     two times the default (4/8/16 weeks, 2/3/6 months) and the data-driven block length of
     Politis and White (2004) with the correction of Patton, Politis and White (2009), computed on
     the paired score difference;
  2. margin sensitivity: equivalence (90% interval inside +-m) for m = 2.5, 5 and 10%;
  3. a two-level (series, then blocks within series) bootstrap of the geometric-mean CRPS ratio
     across series, which treats the series rather than the forecasts as the unit of replication.

Writes results/inference/equivalence_robustness.csv, ..._pooled.csv and results/tables/ed_table_robust.tex.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import EXTERNAL

FR = ["low", "mid", "high", "slovenska_bistrica", "podravje"]
WEEKLY_FR = {"low", "mid", "high"}
REF, TWIN = "sVQ-GAM", "Fourier-GAM"
B = 5000
PROTS = ["operational", "conditional"]


def series(base, d, prot):
    P = pd.read_csv(base / f"benchmark/{prot}/predictions_{d}.csv")
    a = P[P.model == REF].sort_values("date").crps.values
    b = P[P.model == TWIN].sort_values("date").crps.values
    assert len(a) == len(b)
    return a, b


def pw_block(x):
    """Politis-White (2004) / Patton-Politis-White (2009) optimal block length, circular bootstrap."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    kn = max(5, int(np.ceil(np.sqrt(np.log10(n)))))
    mmax = int(np.ceil(np.sqrt(n))) + kn
    acov = np.array([np.dot(x[k:], x[:n - k]) / n for k in range(mmax + 1)])
    rho = acov / acov[0]
    thr = 2 * np.sqrt(np.log10(n) / n)
    mhat = mmax
    for m in range(1, mmax - kn + 1):
        if np.all(np.abs(rho[m:m + kn]) < thr):
            mhat = m
            break
    M = min(2 * mhat, mmax)
    k = np.arange(-M, M + 1)
    t = np.abs(k) / M if M > 0 else np.zeros_like(k, float)
    lam = np.where(t <= 0.5, 1.0, 2 * (1 - t))
    R = acov[np.abs(k)]
    G = np.sum(lam * np.abs(k) * R)
    g0 = np.sum(lam * R)
    D = 4 / 3 * g0 ** 2
    if D <= 0 or G == 0:
        return 1
    b = (2 * G ** 2 / D) ** (1 / 3) * n ** (1 / 3)
    return int(np.clip(np.round(b), 1, n // 3))


def cmb_ratio(a, b, block, rng):
    n = len(a)
    nb = int(np.ceil(n / block))
    st = rng.integers(0, n, size=(B, nb))
    idx = (st[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n] % n
    r = 100 * (a[idx].mean(1) / b[idx].mean(1) - 1)
    return 100 * (a.mean() / b.mean() - 1), np.percentile(r, [5, 95])


def official():
    """90% intervals of the sVQ-GAM vs Fourier-GAM CRPS difference from the main inference (inference.py)."""
    out = {}
    for gname, base in [("France and Slovenia", ROOT / "results"), ("External", ROOT / "results/external")]:
        for prot in PROTS:
            T = pd.read_csv(base / f"inference/{prot}/block_bootstrap_relative_differences.csv")
            T = T[(T.comparator == TWIN) & (T.score == "CRPS")]
            for _, r in T.iterrows():
                out[(gname, prot, r.dataset)] = r
    return out


OFFICIAL = None


def main():
    global OFFICIAL
    OFFICIAL = official()
    rng = np.random.default_rng(30)
    rows, pooled = [], []
    groups = [("France and Slovenia", ROOT / "results", FR, WEEKLY_FR),
              ("External", ROOT / "results/external", list(EXTERNAL), set(EXTERNAL))]
    for gname, base, dsets, weekly in groups:
        for prot in PROTS:
            per = {}
            for d in dsets:
                a, b = series(base, d, prot)
                per[d] = (a, b)
                b0 = 8 if d in weekly else 3
                pw = pw_block(a - b)
                for lab, blk in [("half", max(1, b0 // 2)), ("default", b0), ("double", 2 * b0), ("Politis-White", pw)]:
                    if lab == "default":
                        # the default block length reuses the intervals of the main analysis (inference.py),
                        # so the counts here match those of the main equivalence tables
                        r0 = OFFICIAL[(gname, prot, d)]
                        est, ci = r0.rel_diff_pct, (r0.ci90_lo, r0.ci90_hi)
                    else:
                        est, ci = cmb_ratio(a, b, blk, rng)
                    rows.append(dict(group=gname, protocol=prot, dataset=d, block_rule=lab, block=blk, n=len(a),
                                     rel_diff_pct=est, ci90_lo=ci[0], ci90_hi=ci[1],
                                     eq_2_5=(ci[0] > -2.5) & (ci[1] < 2.5), eq_5=(ci[0] > -5) & (ci[1] < 5),
                                     eq_10=(ci[0] > -10) & (ci[1] < 10)))
            # two-level bootstrap over series and blocks within series: geometric-mean ratio across series
            names = list(per)
            logr = np.log(np.array([per[d][0].mean() / per[d][1].mean() for d in names]))
            boots = np.empty(2000)
            for i in range(2000):
                pick = rng.integers(0, len(names), len(names))
                lr = []
                for j in pick:
                    a, b = per[names[j]]
                    blk = 8 if names[j] in weekly else 3
                    n = len(a); nb = int(np.ceil(n / blk))
                    st = rng.integers(0, n, nb)
                    idx = (st[:, None] + np.arange(blk)[None, :]).ravel()[:n] % n
                    lr.append(np.log(a[idx].mean() / b[idx].mean()))
                boots[i] = np.mean(lr)
            pooled.append(dict(group=gname, protocol=prot, n_series=len(names),
                               gm_rel_diff_pct=100 * (np.exp(logr.mean()) - 1),
                               ci90_lo=100 * (np.exp(np.percentile(boots, 5)) - 1),
                               ci90_hi=100 * (np.exp(np.percentile(boots, 95)) - 1),
                               ci95_lo=100 * (np.exp(np.percentile(boots, 2.5)) - 1),
                               ci95_hi=100 * (np.exp(np.percentile(boots, 97.5)) - 1)))
    R = pd.DataFrame(rows); Pd = pd.DataFrame(pooled)
    out = ROOT / "results/inference"
    R.to_csv(out / "equivalence_robustness.csv", index=False)
    Pd.to_csv(out / "equivalence_robustness_pooled.csv", index=False)

    # LaTeX table: combinations meeting the equivalence criterion, by block rule and margin
    def cnt(g, lab, col):
        h = g[g.block_rule == lab]
        return f"{int(h[col].sum())}/{len(h)}"
    FRg, EXg = R[R.group == "France and Slovenia"], R[R.group == "External"]
    lines = [r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{France and Slovenia (10 combinations)} & \multicolumn{4}{c}{External (22 combinations)} \\",
             r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
             r"Block length & Median & $\pm2.5\%$ & $\pm5\%$ & $\pm10\%$ & Median & $\pm2.5\%$ & $\pm5\%$ & $\pm10\%$ \\",
             r"\midrule"]
    for lab, name in [("half", "Half default"), ("default", "Default"), ("double", "Twice default"),
                      ("Politis-White", "Politis--White")]:
        cells = []
        for g in (FRg, EXg):
            cells += [f"{g[g.block_rule == lab].block.median():.0f}", cnt(g, lab, "eq_2_5"), cnt(g, lab, "eq_5"),
                      cnt(g, lab, "eq_10")]
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule",
              r" & \multicolumn{4}{c}{Pooled difference, \% (90\% interval)} & \multicolumn{4}{c}{Pooled difference, \% (90\% interval)} \\",
              r"\cmidrule(lr){2-5}\cmidrule(l){6-9}"]
    def fm(v):
        t = f"{v:.1f}"
        return "0.0" if t == "-0.0" else t.replace("-", "$-$")
    for prot in PROTS:
        cells = []
        for gname in ["France and Slovenia", "External"]:
            pr = Pd[(Pd.group == gname) & (Pd.protocol == prot)].iloc[0]
            cells.append(r"\multicolumn{4}{c}{" + f"{fm(pr.gm_rel_diff_pct)} ({fm(pr.ci90_lo)} to {fm(pr.ci90_hi)})" + "}")
        lines.append(prot.capitalize() + " protocol & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/tables/ed_table_robust.tex").write_text("\n".join(lines) + "\n")
    print(R.groupby(["group", "block_rule"])[["block", "eq_2_5", "eq_5", "eq_10"]].agg(
        {"block": "median", "eq_2_5": "sum", "eq_5": "sum", "eq_10": "sum"}))
    print(Pd.round(2).to_string())


if __name__ == "__main__":
    main()
