"""
Figure 3 (out-of-sample forecasts, block-bootstrap comparison of scores) and
supplementary figures on relative accuracy, rankings and calibration.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.style import (setup, panel, save, INK, INK2, MUTED, GRID, DOUBLE, MM, MODEL_COL, COHORT_COL, REGION_COL,
                       MODEL_ORDER, DS_ORDER, DS_NAME, DS_SHORT)

setup()
FIG = ROOT / "figures"
WAVES = [("2020-03-02", "2020-05-11"), ("2020-10-05", "2020-12-14"), ("2021-02-01", "2021-04-26"),
         ("2021-11-29", "2022-01-31")]
PROT_MK = {"operational": dict(marker="o", mfc=None), "conditional": dict(marker="o", mfc="white")}


def preds(protocol):
    return pd.concat([pd.read_csv(ROOT / f"results/benchmark/{protocol}/predictions_{d}.csv", parse_dates=["date"])
                      for d in DS_ORDER])


def metrics(protocol):
    M = pd.concat([pd.read_csv(ROOT / f"results/benchmark/{protocol}/metrics_{d}.csv") for d in DS_ORDER])
    return M[~M.model.str.contains("_seed")]


def ts_panel(ax, g, ylab=None, kind="mort"):
    q = g[g.model == "sVQ-GAM"].sort_values("date")
    r = g[g.model == "P-spline GAM"].sort_values("date")
    if kind == "mort":
        ax.fill_between(q.date, q.lo95, q.hi95, color=MODEL_COL["sVQ-GAM"], alpha=0.25, lw=0, step="mid")
        ax.plot(q.date, q.y, color=INK, lw=0.8)
        ax.plot(q.date, q["mean"], color=MODEL_COL["sVQ-GAM"], lw=0.9)
        ax.plot(r.date, r["mean"], color=MODEL_COL["P-spline GAM"], lw=0.7, ls=(0, (2.2, 1.4)))
    else:
        w = 9
        ax.bar(q.date, q.hi95 - q.lo95, bottom=q.lo95, width=w * 2.4, color=MODEL_COL["sVQ-GAM"], alpha=0.25, lw=0)
        ax.plot(q.date, q.y, color=INK, lw=0.8, marker="o", ms=1.8)
        ax.plot(q.date, q["mean"], color=MODEL_COL["sVQ-GAM"], lw=0.9)
        ax.plot(r.date, r["mean"], color=MODEL_COL["P-spline GAM"], lw=0.7, ls=(0, (2.2, 1.4)))
    if ylab:
        ax.set_ylabel(ylab)


def figure3(protocol="operational"):
    P = preds(protocol)
    BS = pd.concat([pd.read_csv(ROOT / f"results/inference/{p}/block_bootstrap_relative_differences.csv")
                    for p in ("operational", "conditional")])
    fig = plt.figure(figsize=(DOUBLE, 182 * MM))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.45, 0.62, 1.25], hspace=0.36, top=0.935, bottom=0.085)
    top = gs[0].subgridspec(3, 1, hspace=0.16)
    for i, c in enumerate(["low", "mid", "high"]):
        ax = fig.add_subplot(top[i])
        for s, e in WAVES:
            ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=GRID, lw=0, zorder=0)
        ts_panel(ax, P[P.dataset == c], "Deaths per 10$^5$" if i == 1 else None)
        for yr in [2022, 2023]:
            ax.axvline(pd.Timestamp(f"{yr}-01-01"), color=MUTED, lw=0.5, ls=(0, (1, 1.5)))
        ax.set_xlim(pd.Timestamp("2021-01-01"), pd.Timestamp("2024-01-01"))
        ax.text(0.995, 0.92, DS_NAME[c], transform=ax.transAxes, ha="right", va="top", fontsize=6, color=INK2)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        if i == 0:
            panel(ax, "a", x=-0.065, y=1.05)
            for yr in (2021, 2022, 2023):
                ax.text(pd.Timestamp(f"{yr}-07-02"), 1.03, f"Test year {yr}",
                        transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.2, color=INK2)
            handles = [Line2D([], [], color=INK, lw=0.8, label="Observed"),
                       Line2D([], [], color=MODEL_COL["sVQ-GAM"], lw=0.9, label="sVQ-GAM, mean"),
                       Patch(color=MODEL_COL["sVQ-GAM"], alpha=0.25, lw=0, label="sVQ-GAM, 95% prediction interval"),
                       Line2D([], [], color=MODEL_COL["P-spline GAM"], lw=0.7, ls=(0, (2.2, 1.4)), label="P-spline GAM, mean"),
                       Patch(color=GRID, lw=0, label="COVID-19 wave")]
            fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.995), fontsize=6.2,
                       handlelength=1.6, columnspacing=0.9)
        if i < 2:
            ax.tick_params(labelbottom=False)
    mid = gs[1].subgridspec(1, 2, wspace=0.18, width_ratios=[1.5, 1])
    for k, (r, rng) in enumerate([("slovenska_bistrica", ("2020-01-01", "2023-01-01")), ("podravje", ("2019-01-01", "2021-01-01"))]):
        ax = fig.add_subplot(mid[k])
        ts_panel(ax, P[P.dataset == r], "Cases per month", kind="lyme")
        ax.set_xlim(pd.Timestamp(rng[0]), pd.Timestamp(rng[1]))
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
        ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
        ax.text(0.01, 0.95, DS_NAME[r], transform=ax.transAxes, ha="left", va="top", fontsize=6, color=INK2)
        panel(ax, "bc"[k], x=-0.1 if k == 0 else -0.15, y=1.03)
    # d: forest plot of relative CRPS differences
    comps = [m for m in MODEL_ORDER if m != "sVQ-GAM"]
    bot = gs[2].subgridspec(1, 5, wspace=0.16)
    for k, d in enumerate(DS_ORDER):
        XL = (-80, 30) if d in ("low", "mid", "high") else (-80, 100)
        ax = fig.add_subplot(bot[k])
        ax.axvspan(-5, 5, color="#f3efe6", lw=0, zorder=0)
        ax.axvline(0, color=INK2, lw=0.6, zorder=1)
        for p, off in [("operational", -0.17), ("conditional", 0.17)]:
            b = BS[(BS.protocol == p) & (BS.dataset == d) & (BS.score == "CRPS")].set_index("comparator")
            for i, m in enumerate(comps):
                if m not in b.index:
                    continue
                r_ = b.loc[m]
                est, lo, hi = r_.rel_diff_pct, r_.ci95_lo, r_.ci95_hi
                col = MODEL_COL.get(m, MUTED)
                y = i + off
                ax.plot([max(lo, XL[0]), min(hi, XL[1])], [y, y], color=col, lw=0.9, solid_capstyle="butt", zorder=2)
                ax.plot([np.clip(est, XL[0], XL[1])], [y], marker="o", ms=2.6, color=col,
                        mfc=col if p == "operational" else "white", mew=0.7, zorder=3)
                if lo < XL[0]:
                    ax.annotate("", xy=(XL[0], y), xytext=(XL[0] + 6, y),
                                arrowprops=dict(arrowstyle="-|>", color=col, lw=0.6, mutation_scale=4))
                if hi > XL[1]:
                    ax.annotate("", xy=(XL[1], y), xytext=(XL[1] - 6, y),
                                arrowprops=dict(arrowstyle="-|>", color=col, lw=0.6, mutation_scale=4))
        ax.set_xlim(*XL); ax.set_ylim(len(comps) - 0.5, -0.6)
        ax.set_yticks(range(len(comps)))
        ax.set_yticklabels(comps if k == 0 else [], fontsize=6.2)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([-60, -30, 0] if XL[1] == 30 else [-50, 0, 50])
        ax.set_title(DS_NAME[d], fontsize=6.5, pad=2)
        for yy in np.arange(0.5, len(comps), 1):
            ax.axhline(yy, color="#f2f2f2", lw=0.4, zorder=0)
        if k == 2:
            ax.set_xlabel("Difference in mean CRPS, sVQ-GAM vs comparator (%; negative favours sVQ-GAM)")
        if k == 0:
            panel(ax, "d", x=-1.05, y=1.04)
    handles = [Line2D([], [], marker="o", color=INK2, ms=3, lw=0.9, label="Operational protocol"),
               Line2D([], [], marker="o", color=INK2, mfc="white", ms=3, lw=0.9, label="Conditional protocol"),
               Patch(color="#f3efe6", label="±5% equivalence margin")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.0), fontsize=6.2)
    save(fig, FIG / "fig3_forecasts")


def ed_relative_and_ranks():
    fig = plt.figure(figsize=(DOUBLE, 205 * MM))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.92], hspace=0.42, top=0.975, bottom=0.05, left=0.17,
                          right=0.93)
    bot = gs[2].subgridspec(1, 2, wspace=0.75)
    for r, prot in enumerate(["operational", "conditional"]):
        M = metrics(prot)
        ax = fig.add_subplot(gs[r])
        W = M.pivot_table(index="model", columns=["dataset", "test_year"], values="MAE")
        W = W.reindex(columns=sorted(W.columns, key=lambda c: (DS_ORDER.index(c[0]), c[1])))
        R = W / W.loc["Persistence"]
        order = [m for m in MODEL_ORDER if m in R.index and m != "Persistence"]
        R = R.loc[order]
        Lg = np.log2(R.values)
        im = ax.imshow(Lg, cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
        ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=6.2)
        ax.set_xticks(range(R.shape[1]))
        ax.set_xticklabels([str(c[1]) for c in R.columns], fontsize=6.0)
        # dataset group labels under the year labels
        cols = list(R.columns)
        for d in DS_ORDER:
            idx = [k for k, c in enumerate(cols) if c[0] == d]
            if not idx:
                continue
            x0, x1 = idx[0] - 0.42, idx[-1] + 0.42
            ax.annotate("", xy=(x0, -0.075), xytext=(x1, -0.075), xycoords=("data", "axes fraction"),
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
            ax.text((x0 + x1) / 2, -0.095, DS_NAME[d], transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=6.2, color=INK2)
        for k in range(1, len(cols)):
            if cols[k][0] != cols[k - 1][0]:
                ax.axvline(k - 0.5, color="white", lw=1.6)
        for i in range(R.shape[0]):
            for j in range(R.shape[1]):
                v = R.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.6,
                        color="white" if abs(np.log2(v)) > 0.95 else INK)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
        cb.set_ticks([-1, 0, 1]); cb.set_ticklabels(["0.5×", "1×", "2×"]); cb.ax.tick_params(labelsize=6)
        cb.outline.set_linewidth(0.4)
        ax.set_title(f"{prot.capitalize()} protocol: test MAE relative to persistence", fontsize=7, loc="left", pad=4)
        panel(ax, "ab"[r], x=-0.2, y=1.04)
        # ranks
        F = pd.read_csv(ROOT / f"results/inference/{prot}/friedman_nemenyi_crps.csv", index_col=0)
        ax = fig.add_subplot(bot[r])
        rk = F.mean_rank_CRPS.sort_values()
        y = np.arange(len(rk))
        ax.hlines(y, 1, rk.values, color=GRID, lw=2)
        ax.scatter(rk.values, y, color=[MODEL_COL.get(m, MUTED) for m in rk.index], s=12, zorder=3, edgecolor="white", lw=0.3)
        ax.set_yticks(y); ax.set_yticklabels(rk.index, fontsize=6.2); ax.invert_yaxis()
        cd = F.nemenyi_CD.iloc[0]
        ax.plot([rk.values[0], rk.values[0] + cd], [-1.2, -1.2], color=INK, lw=1.1, clip_on=False)
        ax.text(rk.values[0] + cd / 2, -1.6, f"critical difference {cd:.1f}", ha="center", va="bottom", fontsize=6.2)
        ax.set_ylim(len(rk) - 0.4, -2.2)
        ax.set_xlim(0.5, 14.5)
        ax.set_xlabel("Mean CRPS rank over 14 blocks (1 = best)")
        pexp = int(np.floor(np.log10(F.friedman_p.iloc[0]))); pman = F.friedman_p.iloc[0] / 10 ** pexp
        ax.set_title(f"{prot.capitalize()} protocol\nFriedman $\\chi^2$ = {F.friedman_chi2.iloc[0]:.0f}, "
                     f"$P$ = {pman:.1f} × 10$^{{{pexp}}}$", fontsize=6.8, loc="left", pad=14)
        ax.set_xticks([1, 5, 10, 14])
        panel(ax, "cd"[r], x=-0.75, y=1.2)
    save(fig, FIG / "ed_fig_relative_ranks")


def ed_calibration():
    fig = plt.figure(figsize=(DOUBLE, 112 * MM))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.6)
    top = gs[0].subgridspec(2, 5, hspace=0.25, wspace=0.25)
    for r, prot in enumerate(["operational", "conditional"]):
        P = preds(prot)
        for k, d in enumerate(DS_ORDER):
            ax = fig.add_subplot(top[r, k])
            pit = P[(P.dataset == d) & (P.model == "sVQ-GAM")].pit.values
            nb = 10 if d in ("low", "mid", "high") else 6
            ax.hist(pit, bins=np.linspace(0, 1, nb + 1), density=True, color=MODEL_COL["sVQ-GAM"], lw=0, alpha=0.85,
                    rwidth=0.9)
            ax.axhline(1, color=INK2, lw=0.6, ls=(0, (2, 2)))
            ax.set_ylim(0, 2.6); ax.set_xticks([0, 0.5, 1])
            if r == 0:
                ax.set_title(DS_NAME[d], fontsize=6.5, pad=2)
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("PIT")
            if k == 0:
                ax.set_ylabel(f"{prot.capitalize()}\ndensity", fontsize=6.2)
            else:
                ax.tick_params(labelleft=False)
            if r == 0 and k == 0:
                panel(ax, "a", x=-0.5, y=1.08)
    ax = fig.add_subplot(gs[1])
    models = [m for m in MODEL_ORDER if m not in ("Seasonal naive",)]
    for prot, dx, mfc in [("operational", -0.16, None), ("conditional", 0.16, "white")]:
        M = metrics(prot)
        for i, m in enumerate(models):
            v = M[M.model == m].Cov95.values
            col = MODEL_COL.get(m, MUTED)
            jit = np.random.default_rng(i).uniform(-0.06, 0.06, len(v))
            ax.scatter(i + dx + jit, v, s=5, color=col, lw=0.5, facecolors=col if mfc is None else "white",
                       edgecolors=col, zorder=3)
            ax.plot([i + dx - 0.1, i + dx + 0.1], [np.mean(v)] * 2, color=INK, lw=0.9, zorder=4)
    ax.axhline(0.95, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks(range(len(models))); ax.set_xticklabels(models, rotation=35, ha="right", fontsize=6.2)
    ax.set_ylabel("Coverage of 95% interval"); ax.set_ylim(0, 1.04)
    handles = [Line2D([], [], marker="o", ls="", color=INK2, ms=3, label="Operational"),
               Line2D([], [], marker="o", ls="", color=INK2, mfc="white", ms=3, label="Conditional"),
               Line2D([], [], color=INK, lw=0.9, label="Mean over 14 blocks")]
    ax.legend(handles=handles, loc="lower right", fontsize=6.2, ncol=3, bbox_to_anchor=(1.0, 1.0), frameon=False)
    panel(ax, "b", x=-0.075, y=1.08)
    save(fig, FIG / "ed_fig_calibration")


if __name__ == "__main__":
    figure3("operational")
    ed_relative_and_ranks()
    ed_calibration()
