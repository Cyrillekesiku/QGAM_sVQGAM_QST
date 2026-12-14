"""
Paired comparison of the bivariate (interaction) smoothers with each other and with the
univariate models of the main benchmark: relative difference in mean CRPS, 100 (mean_A / mean_B - 1), pooled over the
test years of each dataset and protocol, with 95% circular moving-block bootstrap intervals (8 weeks / 3 months,
5,000 resamples).  Output: results/interaction/summary.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DS = ["low", "mid", "high", "slovenska_bistrica", "podravje"]
PAIRS = [("sVQ-GAM-2D", "Fourier-GAM-2D"), ("sVQ-GAM-2D", "Low-rank Fourier-GAM-2D"), ("sVQ-GAM-2D", "sVQ-GAM"),
         ("sVQ-GAM-2D", "Fourier-GAM"), ("Fourier-GAM-2D", "Fourier-GAM"), ("Low-rank Fourier-GAM-2D", "Fourier-GAM"),
         ("sVQ-GAM-2D", "P-spline GAM")]


def main():
    rng = np.random.default_rng(21)
    rows = []
    for prot in ("operational", "conditional"):
        for d in DS:
            f = ROOT / f"results/interaction/{prot}/predictions_{d}.csv"
            if not f.exists():
                continue
            P = pd.concat([pd.read_csv(f), pd.read_csv(ROOT / f"results/benchmark/{prot}/predictions_{d}.csv")])
            years = sorted(pd.read_csv(f).test_year.unique())
            P = P[P.test_year.isin(years)]
            blk = 8 if d in ("low", "mid", "high") else 3
            for a, b in PAIRS:
                A = P[P.model == a].sort_values(["test_year", "date"]); Bm = P[P.model == b].sort_values(["test_year", "date"])
                if A.empty or Bm.empty or len(A) != len(Bm):
                    continue
                x, y = A.crps.values, Bm.crps.values; n = len(x)
                st = rng.integers(0, n, size=(5000, int(np.ceil(n / blk))))
                idx = ((st[:, :, None] + np.arange(blk)) % n).reshape(5000, -1)[:, :n]
                bs = 100 * (x[idx].mean(1) / y[idx].mean(1) - 1)
                rows.append(dict(protocol=prot, dataset=d, A=a, B=b, n=n, years=",".join(map(str, years)),
                                 rel_diff_pct=100 * (x.mean() / y.mean() - 1), ci95_lo=np.percentile(bs, 2.5),
                                 ci95_hi=np.percentile(bs, 97.5), blocks_A_better=None))
    T = pd.DataFrame(rows)
    T.to_csv(ROOT / "results/interaction/summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(T.drop(columns=["blocks_A_better"]).round(2).to_string())


if __name__ == "__main__":
    main()


def latex():
    T = pd.read_csv(ROOT / "results/interaction/summary.csv")
    cols = [("sVQ-GAM-2D", "Fourier-GAM"), ("sVQ-GAM-2D", "Fourier-GAM-2D"), ("sVQ-GAM-2D", "Low-rank Fourier-GAM-2D"),
            ("Fourier-GAM-2D", "Fourier-GAM")]
    DSN = {"low": "Low alt.", "mid": "Mid alt.", "high": "High alt.", "slovenska_bistrica": "Sl.~Bistrica",
           "podravje": "Podravje"}
    L = [r"\begin{tabular}{llcccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{sVQ-GAM-2D vs} & Fourier-GAM-2D vs \\ \cmidrule(lr){3-5}\cmidrule(lr){6-6}",
         r"Protocol & Dataset & Fourier-GAM (additive) & Fourier-GAM-2D & Low-rank Fourier-GAM-2D & Fourier-GAM (additive) \\",
         r"\midrule"]
    for p in ("operational", "conditional"):
        for i, d in enumerate(DS):
            cells = []
            for a, b in cols:
                r = T[(T.protocol == p) & (T.dataset == d) & (T.A == a) & (T.B == b)].iloc[0]
                s = f"{r.rel_diff_pct:+.1f} ({r.ci95_lo:+.1f}, {r.ci95_hi:+.1f})".replace("-", "$-$")
                cells.append(r"\textbf{" + s + "}" if (r.ci95_hi < 0 or r.ci95_lo > 0) else s)
            L.append((p.capitalize() if i == 0 else "") + f" & {DSN[d]} & " + " & ".join(cells) + r" \\")
        if p == "operational":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/tables/ed_table_interaction.tex").write_text("\n".join(L))


if __name__ == "__main__" and "latex" in sys.argv:
    latex()
