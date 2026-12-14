"""Excess-mortality figure and supplementary figures on the naive
construction, architectural ablations and Lyme specification sensitivity."""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.style import (setup, panel, save, INK, INK2, MUTED, GRID, DOUBLE, MM, MODEL_COL, COHORT_COL, REGION_COL,
                       DS_ORDER, DS_NAME, DS_SHORT)

setup()
FIG, R = ROOT / "figures", ROOT / "results"
COH = ["low", "mid", "high"]
CN = {"low": "Low (<300 m)", "mid": "Mid (300–800 m)", "high": "High (≥800 m)"}
PERIODS = ["2020 (from W10)", "2021", "2022", "2023"]
PLAB = {"2020 (from W10)": "Mar–Dec 2020", "2021": "2021", "2022": "2022", "2023": "2023"}


def figure6():
    W = pd.read_csv(R / "excess/excess_weekly.csv", parse_dates=["date"])
    S = pd.read_csv(R / "excess/excess_summary.csv")
    fig = plt.figure(figsize=(DOUBLE, 118 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1], hspace=0.42, wspace=0.42, top=0.9, bottom=0.08)
    top = gs[0, :].subgridspec(1, 3, wspace=0.28)
    for i, c in enumerate(COH):
        ax = fig.add_subplot(top[i])
        g = W[(W.cohort == c) & (W.model == "sVQ-GAM") & (W.scenario == "pre-pandemic")]
        r = 1e5 / g.population
        ax.fill_between(g.date, g.exp_lo * r, g.exp_hi * r, color=MODEL_COL["sVQ-GAM"], alpha=0.25, lw=0)
        ax.fill_between(g.date, g.expected * r, g.observed * r, where=g.observed > g.expected,
                        color=COHORT_COL[c], alpha=0.45, lw=0, interpolate=True)
        ax.plot(g.date, g.expected * r, color=MODEL_COL["sVQ-GAM"], lw=0.8)
        ax.plot(g.date, g.observed * r, color=INK, lw=0.6)
        ax.axvline(pd.Timestamp("2020-03-02"), color=INK2, lw=0.5, ls=(0, (2, 2)))
        ax.set_title(CN[c], fontsize=6.8, loc="left")
        ax.set_ylabel("Deaths per 10$^5$ per week" if i == 0 else "")
        ax.set_ylim(13, 33); ax.set_yticks([15, 20, 25, 30])
        ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if i == 0:
            panel(ax, "a", x=-0.25, y=1.04)
    handles = [Line2D([], [], color=INK, lw=0.6, label="Observed"),
               Line2D([], [], color=MODEL_COL["sVQ-GAM"], lw=0.8, label="Expected without pandemic (sVQ-GAM)"),
               Patch(color=MODEL_COL["sVQ-GAM"], alpha=0.25, lw=0, label="95% prediction interval"),
               Patch(color=COHORT_COL["mid"], alpha=0.45, lw=0, label="Excess")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=6.2)
    # b: excess per period and stratum, sVQ-GAM primary + range over model x baseline combinations
    ax = fig.add_subplot(gs[1, 0:2])
    s = S[S.period.isin(PERIODS)]
    x, ticks, labs = 0.0, [], []
    for p_ in PERIODS:
        for c in COH:
            r = s[(s.period == p_) & (s.cohort == c) & (s.model == "sVQ-GAM") & (s.scenario == "pre-pandemic")].iloc[0]
            allv = s[(s.period == p_) & (s.cohort == c)]
            if p_ == "2023":                     # 2023 is inside the fitting window of two baselines
                allv = allv[allv.scenario == "pre-pandemic"]
            ax.add_patch(plt.Rectangle((x - 0.18, allv.excess_per_100k.min()), 0.36,
                                       allv.excess_per_100k.max() - allv.excess_per_100k.min(),
                                       color=GRID, lw=0, zorder=1))
            ax.errorbar(x, r.excess_per_100k, yerr=[[r.excess_per_100k - r.lo_per_100k], [r.hi_per_100k - r.excess_per_100k]],
                        fmt="o", ms=3, lw=0.9, capsize=1.6, color=COHORT_COL[c], zorder=3)
            ticks.append(x); labs.append({"low": "L", "mid": "M", "high": "H"}[c])
            x += 1
        x += 0.7
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xticks(ticks); ax.set_xticklabels(labs, fontsize=6.2)
    ymin, ymax = s.excess_per_100k.min(), s.hi_per_100k.max()
    ax.set_ylim(min(0, ymin) - 10, ymax * 1.12)
    for i, p_ in enumerate(PERIODS):
        ax.text(i * 3.7 + 1, ymax * 1.06, PLAB[p_], ha="center", va="center", fontsize=6.2, color=INK2)
    ax.set_xlim(-0.7, x - 0.9)
    ax.set_ylabel("Excess deaths per 10$^5$")
    handles = [Line2D([], [], marker="o", ls="", color=INK2, ms=3, label="sVQ-GAM, pre-pandemic baseline (95% PI)"),
               Patch(color=GRID, label="Range over baseline models and fitting periods")]
    ax.legend(handles=handles, loc="upper right", fontsize=6.2, ncol=1, bbox_to_anchor=(1.0, 0.9), frameon=False)
    panel(ax, "b", x=-0.09, y=1.04)
    # c: national P-score validation
    ax = fig.add_subplot(gs[1, 2])
    J = pd.read_csv(R / "excess/owid_pscore_comparison.csv", parse_dates=["monday"]).dropna()
    J = J[(J.monday >= "2020-03-01") & (J.monday <= "2022-12-31")]
    ax.scatter(J.excess_mortality, J.p_score, s=4, color=COHORT_COL["mid"], lw=0, alpha=0.8)
    lo = min(J.excess_mortality.min(), J.p_score.min()) - 3
    hi = max(J.excess_mortality.max(), J.p_score.max()) + 3
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
    rr = np.corrcoef(J.excess_mortality, J.p_score)[0, 1]
    ax.text(0.04, 0.96, f"r = {rr:.2f}\n{len(J)} weeks", transform=ax.transAxes, va="top", fontsize=6.2)
    ax.set_xlabel("World Mortality Dataset P-score (%)"); ax.set_ylabel("This study, P-score (%)")
    panel(ax, "c", x=-0.32, y=1.04)
    save(fig, FIG / "fig6_excess")
    return rr, len(J)


def ed_naive():
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 66 * MM), gridspec_kw=dict(wspace=0.32, width_ratios=[0.9, 1.6], top=0.86))
    ax = axes[0]
    G = json.load(open(R / "quantum/A_original_dead_parameters.json"))
    v = np.array(G["max_abs_gradient_per_parameter"])
    labs = ["θ$_{1,0}$", "θ$_{1,1}$", "θ$_{1,2}$", "θ$_{1,3}$", "θ$_{2,0}$", "θ$_{2,1}$", "θ$_{2,2}$", "θ$_{2,3}$"]
    ax.bar(range(8), v, color=[MODEL_COL["Naive VQ-GAM"] if x > 1e-9 else GRID for x in v], lw=0, width=0.7)
    for i, x in enumerate(v):
        if x < 1e-9:
            ax.text(i, 0.03, "0", ha="center", va="bottom", fontsize=6.2, color=INK2)
    ax.set_xticks(range(8)); ax.set_xticklabels(labs, fontsize=6.2)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Maximum |∂f/∂θ|")
    panel(ax, "a", x=-0.3, y=1.12)
    ax = axes[1]
    xs, xt = 0, []
    for prot, mfc in [("operational", None), ("conditional", "white")]:
        M = pd.concat([pd.read_csv(R / f"benchmark/{prot}/metrics_{d}.csv") for d in DS_ORDER])
        Wd = M.pivot_table(index=["dataset", "test_year"], columns="model", values="CRPS")
        Wd = Wd.reindex(sorted(Wd.index, key=lambda t: (DS_ORDER.index(t[0]), t[1])))
        for k, (m, mk) in enumerate([("Naive VQ-GAM", "s"), ("sVQ-GAM", "o")]):
            ax.scatter(np.arange(len(Wd)) + (-0.14 if prot == "operational" else 0.14), Wd[m] / Wd["P-spline GAM"], marker=mk,
                       s=12, color=MODEL_COL[m], facecolors=MODEL_COL[m] if mfc is None else "white", edgecolors=MODEL_COL[m],
                       lw=0.7, zorder=3)
        lab = [f"{DS_SHORT[a]} {b}" for a, b in Wd.index]
    ax.axhline(1, color=INK2, lw=0.6)
    ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, rotation=90, fontsize=6.2)
    ax.set_ylabel("CRPS relative to P-spline GAM")
    handles = [Line2D([], [], marker="s", ls="", color=MODEL_COL["Naive VQ-GAM"], ms=3.5, label="Naive VQ-GAM"),
               Line2D([], [], marker="o", ls="", color=MODEL_COL["sVQ-GAM"], ms=3.5, label="sVQ-GAM"),
               Line2D([], [], marker="o", ls="", color=INK2, ms=3.5, label="filled: operational"),
               Line2D([], [], marker="o", ls="", color=INK2, mfc="white", ms=3.5, label="open: conditional")]
    ax.legend(handles=handles, fontsize=6.2, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0), frameon=False,
              handletextpad=0.2, columnspacing=0.9)
    panel(ax, "b", x=-0.12, y=1.12)
    save(fig, FIG / "ed_fig_naive")


def ed_ablation():
    A = pd.read_csv(R / "robustness/ablations.csv")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 64 * MM), gridspec_kw=dict(wspace=0.9))
    for k, (d, col, ttl) in enumerate([("low", COHORT_COL["mid"], "Mortality, low altitude, test year 2023"),
                                       ("slovenska_bistrica", REGION_COL["slovenska_bistrica"], "Lyme, Slovenska Bistrica, test year 2022")]):
        ax = axes[k]
        g = A[A.dataset == d].reset_index(drop=True)
        ref = g[g.variant == "N3 L2 (default)"].MAE.iloc[0]
        y = np.arange(len(g))
        vals = (g.MAE / ref).values
        ax.barh(y, vals - 1, left=1, color=[MODEL_COL["sVQ-GAM"] if v == "N3 L2 (default)" else col for v in g.variant],
                height=0.62, lw=0)
        ax.axvline(1, color=INK2, lw=0.6)
        names = []
        for v, K, n in zip(g.variant, g.K, g.n_params):
            if v.startswith("N"):
                nn, ll = v.split()[0][1:], v.split()[1][1:]
                names.append(f"N = {nn}, L = {ll}" + (" (default)" if "default" in v else "") + f"; K = {K}")
            else:
                names.append((v[0].upper() + v[1:]).replace(" x ", " × "))
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=6.2); ax.invert_yaxis()
        lo_, hi_ = min(vals.min(), 0.9), max(vals.max(), 1.1)
        span = hi_ - lo_
        ax.set_xlim(lo_ - 0.32 * span, hi_ + 0.25 * span)
        for i, v in enumerate(vals):
            up = v >= 0.995
            ax.text(v + 0.008 if up else v - 0.008, i, f"{v:.2f}", va="center", ha="left" if up else "right",
                    fontsize=6.2, color=INK2)
        ax.set_xlabel("Test MAE relative to default")
        ax.set_title(ttl, fontsize=6.8, loc="left")
        panel(ax, "ab"[k], x=-0.72, y=1.03)
    save(fig, FIG / "ed_fig_ablations")


def ed_lyme_sensitivity():
    L = pd.read_csv(R / "lyme_sensitivity/lyme_sensitivity.csv")
    variants = list(dict.fromkeys(L.variant))
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 68 * MM), gridspec_kw=dict(wspace=0.18, top=0.86))
    for k, (col, xl, logx) in enumerate([("RR_temp_0_20", "Temperature rate ratio, 20 vs 0 °C", True),
                                        ("seasonal_amplitude", "Seasonal amplitude (max/min)", True),
                                        ("test_MAE", "Test MAE (cases per month)", True)]):
        ax = axes[k]
        for j, (r, off) in enumerate([("slovenska_bistrica", -0.15), ("podravje", 0.15)]):
            g = L[L.region == r].set_index("variant").reindex(variants)
            y = np.arange(len(variants)) + off
            v = g[col].values
            ok = np.isfinite(v)
            ax.scatter(v[ok], y[ok], s=13, color=REGION_COL[r], zorder=3, label=DS_NAME[r])
            for yy, ok_ in zip(y, ok):
                if not ok_ and j == 0:
                    ax.text(0.5, yy + 0.15, "term omitted", fontsize=5.6, color=MUTED, va="center", ha="center",
                            transform=ax.get_yaxis_transform())
        if logx:
            ax.set_xscale("log")
            tk = [[1, 2, 5, 10], [1, 1.5, 2, 3, 4], [1, 2, 5, 10, 20]][k]
            ax.set_xticks(tk); ax.set_xticklabels([f"{t:g}" for t in tk])
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            ax.set_xlim([(0.9, 16), (0.9, 4.2), (0.9, 30)][k])
        ax.set_yticks(range(len(variants)))
        ax.set_yticklabels([v.replace(" x ", " × ").replace("m-1", "m − 1") for v in variants] if k == 0 else [], fontsize=6.2)
        ax.set_ylim(len(variants) - 0.5, -0.5)
        ax.set_xlabel(xl)
        for yy in np.arange(0.5, len(variants), 1):
            ax.axhline(yy, color="#f2f2f2", lw=0.4, zorder=0)
        if k == 0:
            fig.legend(*ax.get_legend_handles_labels(), fontsize=6.2, loc="upper center", ncol=2,
                       bbox_to_anchor=(0.42, 1.0), frameon=False)
            panel(ax, "a", x=-1.2, y=1.05)
        else:
            panel(ax, "bc"[k - 1], x=-0.06, y=1.05)
    save(fig, FIG / "ed_fig_lyme_sensitivity")


if __name__ == "__main__":
    which = sys.argv[1:] or ["6", "naive", "abl", "lyme"]
    if "6" in which:
        print(figure6())
    if "naive" in which:
        ed_naive()
    if "abl" in which:
        ed_ablation()
    if "lyme" in which:
        ed_lyme_sensitivity()
