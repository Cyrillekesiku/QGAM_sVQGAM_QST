"""
LaTeX tables of the sensitivity analyses (node_training, lambda_uncertainty, dependence, hybrid,
synthetic_interaction and input_dependent_noise).

Outputs (results/tables/): rev_table_cost.tex, rev_table_lambda.tex, rev_table_dependence.tex, rev_table_hybrid.tex,
rev_table_synthetic.tex, rev_table_input_noise.tex
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
T = ROOT / "results/tables"
T.mkdir(parents=True, exist_ok=True)
DSN = {"low": "Low", "mid": "Mid", "high": "High", "slovenska_bistrica": "Sl. Bistrica", "podravje": "Podravje"}
PN = {"operational": "Operational", "conditional": "Conditional"}


def sg(x, d=1):
    s = f"{x:.{d}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace("-", "$-$")


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def ci(e, lo, hi, d=1):
    return f"{sg(e, d)} ({sg(lo, d)}, {sg(hi, d)})"


def write(name, lines):
    (T / name).write_text("\n".join(lines) + "\n")
    print("wrote", name)


def cost():
    S = pd.read_csv(R / "nodes/cost_by_block.csv")
    L = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Data & Strategy & $M$ & Training & Evaluation & Total & Shots \\",
         r" & & (median) & executions & executions & range & (4096 per execution) \\", r"\midrule"]
    for g, gl in [("France and Slovenia", "France and Slovenia"), ("External", "External validation")]:
        for k, (st, sl) in enumerate([("direct", "Direct"), ("nodes", "Nodes")]):
            x = S[(S.group == g) & (S.strategy == st)]
            L.append(f"{gl if k == 0 else ''} & {sl} & {int(x.M.median())} & {sci(x.train_circuits.median())} & "
                     f"{sci(x.eval_circuits.median())} & {sci(x.total_circuits.min())}--{sci(x.total_circuits.max())} & "
                     f"{sci(x.total_shots.median())} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("rev_table_cost.tex", L)


def lam():
    S = pd.read_csv(R / "lambda_uncertainty/summary.csv")
    L = [r"\begin{tabular}{lllccccc}", r"\toprule",
         r"Protocol & Dataset & Predictive & CRPS vs plug-in (\%) & Cov.~95\% & Cov.~50\% & Width 95\% & Ljung--Box $P$ \\",
         r"\midrule"]
    for p in ["operational", "conditional"]:
        for i, d in enumerate(DSN):
            for k, (m, ml) in enumerate([("plug-in", "Plug-in"), ("averaged", "Averaged"), ("bootstrap", "Bootstrap")]):
                r = S[(S.protocol == p) & (S.dataset == d) & (S.method == m)]
                if r.empty:
                    continue
                r = r.iloc[0]
                c = "--" if m == "plug-in" else ci(r.rel_CRPS_vs_plugin, r.ci95_lo, r.ci95_hi)
                L.append(f"{PN[p] if (i == 0 and k == 0) else ''} & {DSN[d] if k == 0 else ''} & {ml} & {c} & "
                         f"{r.Cov95:.2f} & {r.Cov50:.2f} & {sg(r.Width95, 2)} & {r.LB_p_l1:.2f} \\\\")
        if p == "operational":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("rev_table_lambda.tex", L)


def dependence():
    S = pd.read_csv(R / "dependence/summary.csv")
    L = [r"\begin{tabular}{lllccccc}", r"\toprule",
         r"Protocol & Dataset & Working residual & CRPS vs AR(1) (\%) & Cov.~95\% & LB $P$ (lag 4/3) & LB $P$ (lag 8/6) & lag-1 ACF \\",
         r"\midrule"]
    for p in ["operational", "conditional"]:
        for i, d in enumerate(DSN):
            for k, m in enumerate(["AR(1)", "AR(2)", "AR(3)"]):
                r = S[(S.protocol == p) & (S.dataset == d) & (S.model == m)]
                if r.empty:
                    continue
                r = r.iloc[0]
                c = "--" if m == "AR(1)" else ci(r.rel_vs_ar1, r.ci95_lo, r.ci95_hi)
                L.append(f"{PN[p] if (i == 0 and k == 0) else ''} & {DSN[d] if k == 0 else ''} & {m} & {c} & "
                         f"{r.Cov95:.2f} & {r.LB_p_l1:.3f} & {r.LB_p_l2:.3f} & {sg(r.acf1, 2)} \\\\")
        if p == "operational":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("rev_table_dependence.tex", L)


def hybrid():
    S = pd.read_csv(R / "hybrid/summary.csv")
    L = [r"\begin{tabular}{llllcccc}", r"\toprule",
         r"Data & Protocol & Hybrid & Series & vs \svq: median (range), \% & better / worse & vs LightGBM: median (range), \% & Cov.~95\% \\",
         r"\midrule"]
    for g, gl in [("fr", "France and Slovenia"), ("ext", "External validation")]:
        for i, p in enumerate(["operational", "conditional"]):
            for k, h in enumerate(["Residual correction", "Stacking"]):
                x = S[(S.group == g) & (S.protocol == p) & (S.model == h)]
                if x.empty:
                    continue
                bw = f"{int((x.vs_svq_hi < 0).sum())} / {int((x.vs_svq_lo > 0).sum())}"
                L.append(f"{gl if (i == 0 and k == 0) else ''} & {PN[p] if k == 0 else ''} & {h} & {len(x)} & "
                         f"{sg(x.rel_vs_svq.median())} ({sg(x.rel_vs_svq.min())}, {sg(x.rel_vs_svq.max())}) & {bw} & "
                         f"{sg(x.rel_vs_lgbm.median())} ({sg(x.rel_vs_lgbm.min())}, {sg(x.rel_vs_lgbm.max())}) & "
                         f"{x.Cov95.mean():.2f} \\\\")
        if g == "fr":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("rev_table_hybrid.tex", L)


def synthetic():
    S = pd.read_csv(R / "synthetic/all_rows.csv")
    ref = S[S.model == "Additive sVQ-GAM"].set_index(["pattern", "gamma", "rep"]).CRPS
    S["rel"] = [100 * (r.CRPS / ref.loc[(r.pattern, r.gamma, r.rep)] - 1) for r in S.itertuples()]
    order = [("none", 0.0), ("smooth", 0.1), ("smooth", 0.05), ("rank-two", 0.1), ("high", 0.1), ("full-rank", 0.1),
             ("full-rank", 0.05)]
    PL = {"none": "None", "smooth": "Rank one, low frequency", "rank-two": "Rank two", "high": "Rank one, high frequency",
          "full-rank": "Full rank"}
    ML = ["Additive sVQ-GAM", "sVQ-GAM-2D", "Low-rank Fourier-GAM-2D", "Fourier-GAM-2D"]
    MLL = {"Additive sVQ-GAM": "Additive \\svq", "sVQ-GAM-2D": "sVQ-GAM-2D", "Low-rank Fourier-GAM-2D": "Rank-2 Fourier-GAM-2D",
           "Fourier-GAM-2D": "Tensor Fourier-GAM-2D"}
    L = [r"\begin{tabular}{lllccccc}", r"\toprule",
         r"Interaction & $\gamma$ & Model & Parameters & Replicates & CRPS vs additive (\%) & RMSE $\log\mu$, test & RMSE $\log\mu$, training \\",
         r"\midrule"]
    for i, (pat, gam) in enumerate(order):
        X = S[(S.pattern == pat) & (np.isclose(S.gamma, gam))]
        if X.empty:
            continue
        for k, m in enumerate(ML):
            x = X[X.model == m]
            rel = "--" if m == ML[0] else f"{sg(x.rel.mean())} ({sg(x.rel.min())}, {sg(x.rel.max())})"
            L.append(f"{PL[pat] if k == 0 else ''} & {f'{gam:.2f}' if k == 0 else ''} & {MLL[m]} & {int(x.n_params.iloc[0])} & "
                     f"{len(x)} & {rel} & {x.rmse_logmu_test.mean():.3f} & {x.rmse_logmu_train.mean():.3f} \\\\")
        if i < len(order) - 1:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("rev_table_synthetic.tex", L)


def input_noise():
    S = pd.read_csv(R / "input_noise/input_dependent_noise.csv")
    S["shots"] = S.shots.astype(str)
    NL = {"over-rotation": "Over-rotation $\\epsilon$", "dep(u)": "Depolarizing $p(u)$", "ZZ(u)": "$ZZ$ coupling $z(u)$",
          "ZZ (fixed)": "$ZZ$ coupling, fixed", "drift": "Drift of $\\epsilon$"}
    L = [r"\begin{tabular}{llcccccccc}", r"\toprule",
         r" & & \multicolumn{4}{c}{Low altitude, 2023} & \multicolumn{4}{c}{Slovenska Bistrica, 2022} \\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
         r"Error & Level & Direct & Nodes & Direct, recal. & Nodes, recal. & Direct & Nodes & Direct, recal. & Nodes, recal. \\",
         r"\midrule"]
    for noise in ["over-rotation", "dep(u)", "ZZ(u)", "ZZ (fixed)", "drift"]:
        X = S[(S.noise == noise) & (S.shots == "4096")]
        for k, lev in enumerate(sorted(X.level.unique())):
            cells = []
            for d in ["low", "slovenska_bistrica"]:
                for st, po in [("direct", "raw"), ("nodes", "raw"), ("direct", "recalibrated"), ("nodes", "recalibrated")]:
                    r = X[(X.dataset == d) & (X.level == lev) & (X.strategy == st) & (X.post == po)]
                    cells.append(f"{r.rel_CRPS.iloc[0]:.3f}" if len(r) else "--")
            L.append(f"{NL[noise] if k == 0 else ''} & {lev:g} & " + " & ".join(cells) + r" \\")
        L.append(r"\addlinespace")
    L = L[:-1] + [r"\bottomrule", r"\end{tabular}"]
    write("rev_table_input_noise.tex", L)


if __name__ == "__main__":
    for f in (sys.argv[1:] or ["cost", "lam", "dependence", "hybrid", "synthetic", "input_noise"]):
        try:
            globals()[f]()
        except FileNotFoundError as e:
            print("skip", f, e)
