"""Summary tables in LaTeX, built from the result files only."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, OUT = ROOT / "results", ROOT / "results/tables"
OUT.mkdir(parents=True, exist_ok=True)
DS = ["low", "mid", "high", "slovenska_bistrica", "podravje"]
DSN = {"low": "Low alt.", "mid": "Mid alt.", "high": "High alt.", "slovenska_bistrica": "Sl.~Bistrica", "podravje": "Podravje"}
ORDER = ["sVQ-GAM", "VQ-GAM (λ = 0)", "Fourier-GAM", "P-spline GAM", "NB-GLM (Serfling)", "pyGAM (Gaussian)", "ARIMAX-DHR", "LightGBM", "SVR",
         "LSTM", "QNN", "Quantum kernel (QKRR)", "Naive VQ-GAM", "Persistence", "Seasonal naive"]
LAB = {"sVQ-GAM": "\\textbf{sVQ-GAM}", "VQ-GAM (λ = 0)": "VQ-GAM ($\\lambda=0$)", "NB-GLM (Serfling)": "NB-GLM (Serfling)", "Quantum kernel (QKRR)": "Quantum kernel (QKRR)"}
RULE_BEFORE = {"QNN", "Persistence"}



def _sg(v):
    """Signed one-decimal number without a signed zero."""
    t = f"{v:+.1f}"
    return "0.0" if t in ("+0.0", "-0.0") else t

def f(v, d=2):
    return "--" if pd.isna(v) else f"{v:.{d}f}"


def pval(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def table_scores(protocol, fname):
    T = pd.read_csv(R / f"inference/{protocol}/pooled_out_of_sample.csv")
    rk = pd.read_csv(R / f"inference/{protocol}/friedman_nemenyi_crps.csv", index_col=0)
    L = [r"\begin{tabular}{l" + "cc" * 5 + "c}", r"\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DSN[d]}}}" for d in DS) + r" & Mean \\",
         "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(5)),
         "Model" + " & MAE & CRPS" * 5 + r" & rank \\", r"\midrule"]
    best_m = {d: T[T.dataset == d].MAE.min() for d in DS}
    best_c = {d: T[T.dataset == d].CRPS.min() for d in DS}
    for m in ORDER:
        if m in RULE_BEFORE:
            L.append(r"\midrule")
        row = [LAB.get(m, m)]
        for d in DS:
            g = T[(T.dataset == d) & (T.model == m)].iloc[0]
            dd = 1 if d == "podravje" else 2
            row.append(f"\\textbf{{{f(g.MAE, dd)}}}" if np.isclose(g.MAE, best_m[d]) else f(g.MAE, dd))
            row.append(f"\\textbf{{{f(g.CRPS, dd)}}}" if np.isclose(g.CRPS, best_c[d]) else f(g.CRPS, dd))
        r_ = rk.loc[m, "mean_rank_CRPS"]
        row.append(f"\\textbf{{{f(r_, 1)}}}" if np.isclose(r_, rk.mean_rank_CRPS.min()) else f(r_, 1))
        L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / fname).write_text("\n".join(L).replace("λ = 0", "$\\lambda=0$").replace(" x ", " $\\times$ "))


def table_equivalence():
    L = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"Protocol & Dataset & \multicolumn{2}{c}{vs Fourier-GAM} & \multicolumn{2}{c}{vs P-spline GAM} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
         r" & & $\Delta$MAE (90\% CI) & $\Delta$CRPS (90\% CI) & $\Delta$MAE (90\% CI) & $\Delta$CRPS (90\% CI) \\", r"\midrule"]
    for p in ["operational", "conditional"]:
        B = pd.read_csv(R / f"inference/{p}/block_bootstrap_relative_differences.csv")
        for i, d in enumerate(DS):
            cells = []
            for c in ["Fourier-GAM", "P-spline GAM"]:
                for sc in ["MAE", "CRPS"]:
                    r = B[(B.dataset == d) & (B.comparator == c) & (B.score == sc)].iloc[0]
                    eq = (r.ci90_lo > -5) and (r.ci90_hi < 5)
                    txt = f"{_sg(r.rel_diff_pct)} ({_sg(r.ci90_lo)}, {_sg(r.ci90_hi)})"
                    cells.append(("\\textbf{" + txt + "}") if eq else txt)
            L.append((p.capitalize() if i == 0 else "") + f" & {DSN[d]} & " + " & ".join(cells) + r" \\")
        if p == "operational":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "ed_table_equivalence.tex").write_text("\n".join(L).replace("λ = 0", "$\\lambda=0$").replace(" x ", " $\\times$ "))


def table_dm():
    comps = ["VQ-GAM (λ = 0)", "Fourier-GAM", "P-spline GAM", "NB-GLM (Serfling)", "pyGAM (Gaussian)", "ARIMAX-DHR", "LightGBM", "SVR", "LSTM",
             "QNN", "Quantum kernel (QKRR)", "Naive VQ-GAM", "Persistence", "Seasonal naive"]
    L = [r"\begin{tabular}{l" + "cc" * 5 + "}", r"\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DSN[d]}}}" for d in DS) + r" \\",
         "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(5)),
         "Comparator" + " & Op. & Cond." * 5 + r" \\", r"\midrule"]
    D = {p: pd.read_csv(R / f"inference/{p}/diebold_mariano_hac_holm.csv") for p in ["operational", "conditional"]}
    for c in comps:
        row = [c]
        for d in DS:
            for p in ["operational", "conditional"]:
                g = D[p][(D[p].dataset == d) & (D[p].comparator == c) & (D[p].loss == "crps")].iloc[0]
                sign = "$\\blacktriangledown$" if g.DM_HLN < 0 else "$\\vartriangle$"   # sVQ-GAM better / worse
                txt = f"{pval(g.p_holm)}\\,{sign}"
                row.append(("\\textbf{" + txt + "}") if g.p_holm < 0.05 else txt)
        L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "ed_table_dm.tex").write_text("\n".join(L).replace("λ = 0", "$\\lambda=0$").replace(" x ", " $\\times$ "))


def table_calibration():
    L = [r"\begin{tabular}{lllcccccc}", r"\toprule",
         r"Protocol & Model & Dataset & $n$ & Cov.~50\% & Cov.~95\% & KS $P$ (PIT) & Ljung--Box $P$ & lag-1 ACF \\", r"\midrule"]
    for p in ["operational", "conditional"]:
        C = pd.read_csv(R / f"inference/{p}/calibration_residuals.csv")
        for k, (mod, ml) in enumerate([("sVQ-GAM", "sVQ-GAM"), ("VQ-GAM (λ = 0)", "VQ-GAM ($\\lambda=0$)")]):
            for i, d in enumerate(DS):
                r = C[(C.dataset == d) & (C.model == mod)].iloc[0]
                L.append((p.capitalize() if (i == 0 and k == 0) else "") + " & " + (ml if i == 0 else "") +
                         f" & {DSN[d]} & {int(r.n)} & {r.Cov50:.2f} & {r.Cov95:.2f} & "
                         f"{pval(r.KS_p)} & {pval(r.LB_p_l1)} (lag {int(r.LB_lag1)}) & {(lambda t: "0.00" if t in ("+0.00", "-0.00") else t)(f"{r.resid_acf1:+.2f}")} \\\\")
            if k == 0:
                L.append(r"\cmidrule{2-9}")
        if p == "operational":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "ed_table_calibration.tex").write_text("\n".join(L).replace("λ = 0", "$\\lambda=0$").replace(" x ", " $\\times$ "))


def table_data():
    S = pd.read_csv(ROOT / "data/processed/cohort_summary.csv")
    D = pd.read_csv(R / "eda/timeseries_diagnostics.csv")
    Ly = pd.read_csv(R / "eda/lyme_summary.csv")
    rows = [("Departments", [f"{int(v)}" for v in S.n_nuts3]),
            ("Station altitude, mean (range), m", [f"{a:.0f} ({b})" for a, b in zip(S.station_altitude_mean_m, S.station_altitude_range_m)]),
            ("Population 2018 (millions)", [f"{v:.1f}" for v in S.population_2018_millions]),
            ("Share aged 65+ in 2018 (\\%)", [f"{100 * v:.1f}" for v in S.pop65_share_2018]),
            ("Deaths 2018--2023", [f"{v:,.0f}".replace(",", "{,}") for v in S.total_deaths_2018_2023]),
            ("Weekly rate per $10^5$, mean (s.d.)", [f"{a:.2f} ({b:.2f})" for a, b in zip(D["mean"], D.sd)]),
            ("Rate: pre-pandemic / pandemic / post-acute", [f"{a:.1f} / {b:.1f} / {c:.1f}" for a, b, c in
                                                          zip(D.rate_mean_prepandemic, D.rate_mean_pandemic, D.rate_mean_postacute)]),
            ("Winter/summer ratio, 2018--2019", [f"{v:.2f}" for v in D.winter_summer_ratio_prepandemic]),
            ("STL seasonal strength", [f"{v:.2f}" for v in D.stl_seasonal_strength]),
            ("Spearman $\\rho$: rate vs weekly mean temperature", [f"{v:.2f}" for v in D.spearman_rate_TM]),
            ("Spearman $\\rho$: rate vs PM$_{2.5}$", [f"{v:.2f}" for v in D.spearman_rate_pm25]),
            ("Mean temperature (\\textdegree C)", [f"{v:.1f}" for v in S.TM_mean]),
            ("Frost duration (min day$^{-1}$)", [f"{v:.0f}" for v in S.frost_min_mean]),
            ("ADF $P$ / KPSS $P$", [f"{a:.3f} / $>${b:.2f}" for a, b in zip(D.adf_p, D.kpss_p)])]
    L = [r"\begin{tabular}{lccc}", r"\toprule", r" & Low ($<$300 m) & Mid (300--800 m) & High ($\geq$800 m) \\", r"\midrule"]
    for k, v in rows:
        L.append(k + " & " + " & ".join(v) + r" \\")
    a, b = Ly.iloc[0], Ly.iloc[1]
    L += [r"\midrule", r"\textit{Lyme borreliosis} & \multicolumn{3}{l}{Slovenska Bistrica / Podravje} \\",
          f"Months & \\multicolumn{{3}}{{l}}{{{int(a.n_months)} / {int(b.n_months)}}} \\\\",
          f"Cases per month, mean (s.d.) & \\multicolumn{{3}}{{l}}{{{a.mean_cases:.1f} ({a.sd:.1f}) / {b.mean_cases:.1f} ({b.sd:.1f})}} \\\\",
          f"Variance-to-mean ratio & \\multicolumn{{3}}{{l}}{{{a.var_mean_ratio:.1f} / {b.var_mean_ratio:.1f}}} \\\\",
          f"Months with zero cases (\\%) & \\multicolumn{{3}}{{l}}{{{100 * a.zero_share:.0f} / {100 * b.zero_share:.0f}}} \\\\",
          f"Spearman $\\rho$: cases vs temperature & \\multicolumn{{3}}{{l}}{{{a.spearman_cases_t2m:.2f} / {b.spearman_cases_t2m:.2f}}} \\\\",
          r"\bottomrule", r"\end{tabular}"]
    (OUT / "ed_table_data.tex").write_text("\n".join(L).replace("λ = 0", "$\\lambda=0$").replace(" x ", " $\\times$ "))


def table_circuits_cost():
    E = pd.read_csv(R / "quantum/E_resources.csv")
    B = pd.read_csv(R / "quantum/B_expressibility_entanglement.csv")
    D = pd.read_csv(R / "quantum/D_jacobian_rank.csv")
    L = [r"\begin{tabular}{lcccccccc}", r"\toprule",
         r"Smoother & $N$ & $L$ & $K$ & Param. & Jac.~rank & CNOT (native CZ) & Native depth & KL / $Q$ \\", r"\midrule"]
    for _, e in E.iterrows():
        cfg = e.config
        b = B[B.config == cfg]
        if cfg.startswith("naive"):
            N, Lr, K, par, rk, name = 4, 1, 2, 8, D[D.note.notna()].rank_max.iloc[0], "Naive"
        else:
            N, Lr = int(cfg.split("N=")[1][0]), int(cfg.split("L=")[1][0])
            K = N * Lr; par = 3 * N * (Lr + 1) + N
            rk = D[(D.N == N) & (D.L == Lr) & D.note.isna()].rank_max.iloc[0]
            name = "VQ-GAM smoother" + (" (default)" if (N, Lr) == (3, 2) else "")
        kl = f"{b.expressibility_KL.iloc[0]:.3f} / {b.MW_entanglement_mean.iloc[0]:.2f}" if len(b) else "--"
        L.append(f"{name} & {N} & {Lr} & {K} & {par} & {rk} & {e.logical_cnot} ({e.native_cz}) & {e.depth_native} & {kl} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "ed_table_circuits.tex").write_text("\n".join(L).replace("λ = 0", "$\\lambda=0$").replace(" x ", " $\\times$ "))
    C = pd.read_csv(R / "cost/cost_by_block.csv")
    models = ["sVQ-GAM", "VQ-GAM (λ = 0)", "Fourier-GAM", "P-spline GAM", "NB-GLM (Serfling)", "ARIMAX-DHR", "LSTM", "QNN", "Quantum kernel (QKRR)",
              "Naive VQ-GAM"]
    L = [r"\begin{tabular}{lccc}", r"\toprule",
         r"Model & Training time per block, s (median; range) & Circuit executions per block (median) & Shots at 4{,}096 \\", r"\midrule"]
    for m in models:
        g = C[C.model == m]
        circ = g.circuit_executions.median()
        def sci(x, d):
            m_, e_ = f"{x:.{d}e}".split("e")
            return f"{m_}\\times10^{{{int(e_)}}}"
        cs = "--" if np.isnan(circ) else sci(circ, 2)
        sh = "--" if np.isnan(circ) else sci(circ * 4096, 1)
        med = g.train_seconds.median()
        meds = "$<$1" if med < 0.5 else f"{med:.0f}"
        L.append(f"{m} & {meds} ({g.train_seconds.min():.0f}--{g.train_seconds.max():.0f}) & "
                 f"{'$' + cs + '$' if cs != '--' else cs} & {'$' + sh + '$' if sh != '--' else sh} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "ed_table_cost.tex").write_text("\n".join(L).replace("λ = 0", "$\\lambda=0$").replace(" x ", " $\\times$ "))


def table_excess():
    S = pd.read_csv(R / "excess/excess_summary.csv")
    PER = ["2020 (from W10)", "2021", "2022", "2023"]
    PL = {"2020 (from W10)": "Mar--Dec 2020", "2021": "2021", "2022": "2022", "2023": "2023"}
    L = [r"\begin{tabular}{llccc}", r"\toprule", r"Period & Estimate & Low & Mid & High \\", r"\midrule"]
    for p_ in PER:
        cells_vq, cells_rng, cells_p = [], [], []
        for c in ["low", "mid", "high"]:
            r = S[(S.period == p_) & (S.model == "sVQ-GAM") & (S.cohort == c) & (S.scenario == "pre-pandemic")].iloc[0]
            a = S[(S.period == p_) & (S.cohort == c)]
            if p_ == "2023":
                a = a[a.scenario == "pre-pandemic"]
            cells_vq.append(f"{r.excess_per_100k:.0f} ({r.lo_per_100k:.0f}, {r.hi_per_100k:.0f})")
            cells_p.append(f"{r.p_score:.1f}\\% ({r.p_lo:.1f}, {r.p_hi:.1f})")
            cells_rng.append(f"{a.excess_per_100k.min():.0f} to {a.excess_per_100k.max():.0f}")
        L.append(f"{PL[p_]} & Excess per $10^5$, sVQ-GAM (95\\% PI) & " + " & ".join(cells_vq) + r" \\")
        L.append(r" & P-score, sVQ-GAM (95\% PI) & " + " & ".join(cells_p) + r" \\")
        L.append((r" & Range over 3 models (pre-pandemic baseline)$^{a}$ & " if p_ == "2023" else r" & Range over 9 model--baseline fits & ") + " & ".join(cells_rng) + r" \\")
        L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "ed_table_excess.tex").write_text("\n".join(L).replace("λ = 0", "$\\lambda=0$").replace(" x ", " $\\times$ "))


def table_effects():
    T = pd.read_csv(R / "bootstrap/summaries.csv")
    S = R / "bootstrap/summaries_1000.csv"
    S = pd.read_csv(S) if S.exists() else None
    S = None if S is None else S[S.model.str.startswith("Fourier-GAM")]
    cols = "llccc" if S is not None else "llcc"
    head = (r"Dataset & Quantity & \svq{}, direct & \svq{} $\lambda$, 1000 refits & P-spline GAM \\" if S is not None else
            r"Dataset & Quantity & sVQ-GAM, median (95\% CI) & P-spline GAM, median (95\% CI) \\")
    L = [rf"\begin{{tabular}}{{{cols}}}", r"\toprule", head, r"\midrule"]
    for d in DS:
        g = T[T.dataset == d]
        for i, q in enumerate(dict.fromkeys(g.quantity)):
            a = g[(g.quantity == q) & (g.model == "sVQ-GAM")].iloc[0]
            b = g[(g.quantity == q) & (g.model == "P-spline GAM")].iloc[0]
            dd = 1 if "MMT" in q else 2
            fm = lambda r: f"{r['median']:.{dd}f} ({r.ci_lo:.{dd}f}, {r.ci_hi:.{dd}f})"
            mid = ""
            if S is not None:
                c = S[(S.dataset == d) & (S.quantity == q)]
                mid = " & " + (fm(c.iloc[0]) if len(c) else "--")
            L.append((DSN[d] if i == 0 else "") + f" & {q.replace('°C', '\\textdegree C').replace('1e5', '$10^5$')} & "
                     f"{fm(a)}{mid} & {fm(b)} \\\\")
        L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "ed_table_effects.tex").write_text("\n".join(L).replace("λ = 0", "$\\lambda=0$").replace(" x ", " $\\times$ "))


def table_lyme():
    T = pd.read_csv(R / "lyme_sensitivity/lyme_sensitivity.csv")
    L = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{3}{c}{Slovenska Bistrica (test 2022)} & \multicolumn{3}{c}{Podravje (test 2020)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Specification & RR$_{20:0}$ & Seasonal amp. & Test MAE & RR$_{20:0}$ & Seasonal amp. & Test MAE \\", r"\midrule"]
    for v in dict.fromkeys(T.variant):
        row = [v]
        for r in ["slovenska_bistrica", "podravje"]:
            g = T[(T.variant == v) & (T.region == r)].iloc[0]
            row += [f(g.RR_temp_0_20, 2), f(g.seasonal_amplitude, 2), f(g.test_MAE, 2 if r == "slovenska_bistrica" else 1)]
        L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "ed_table_lyme.tex").write_text("\n".join(L).replace("λ = 0", "$\\lambda=0$").replace(" x ", " $\\times$ "))


if __name__ == "__main__":
    for fn in [lambda: table_scores("operational", "table1.tex"), lambda: table_scores("conditional", "ed_table_scores_conditional.tex"),
               table_equivalence, table_dm, table_calibration, table_data, table_circuits_cost, table_excess, table_effects,
               table_lyme]:
        try:
            fn()
        except FileNotFoundError as e:
            print("skipped:", e)
    # typographic minus signs in numeric cells: "-1.2" -> "$-$1.2" (hyphens in ranges such as 2018--2023 and in
    # labels such as t-1 are left alone)
    import re
    for fname in ["table1.tex", "ed_table_scores_conditional.tex", "ed_table_equivalence.tex", "ed_table_dm.tex",
                  "ed_table_calibration.tex", "ed_table_data.tex", "ed_table_circuits.tex", "ed_table_cost.tex",
                  "ed_table_excess.tex", "ed_table_effects.tex", "ed_table_lyme.tex", "ed_table_interaction.tex",
                  "ext_table_equivalence.tex", "ext_table_scores.tex"]:
        fp = OUT / fname
        if fp.exists():
            t = re.sub(r"(?<![\w$\-])(?<!\^\{)(?<!_\{)-(?=\d)", "$-$", fp.read_text())
            t = re.sub(r"(\$-\$|\+)0\.0(?![0-9])", "0.0", t)                      # no signed zeros
            t = t.replace("PM2.5", "PM$_{2.5}$").replace("months m-1", "month $m-1$").replace("month m-1", "month $m-1$")
            t = t.replace("(N=1, L=1)", "($N=1$, $L=1$)").replace("4{,}096", "4096")
            t = t.replace("RR$_{20:0}$", "RR$_T$")
            t = re.sub(r"\((\d+)-(\d+)\)", r"(\1--\2)", t)                     # numeric ranges: en dash
            t = t.replace("weeks t-1..t-3", "weeks $t-1$ to $t-3$")
            fp.write_text(t)
    print(sorted(p.name for p in OUT.iterdir()))
