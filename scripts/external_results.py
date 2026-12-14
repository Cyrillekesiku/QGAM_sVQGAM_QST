"""
Figure and tables of the external validation (England and Wales, Chicago).

Requires the external benchmark (scripts/run_external.py) and its inference
(python scripts/inference.py --external operational conditional).

Outputs
  figures/fig7_external.{pdf,png}
  results/tables/ext_table_scores.tex          pooled accuracy and ranks, both protocols
  results/tables/ext_table_equivalence.tex     sVQ-GAM vs Fourier-GAM, P-spline GAM, unpenalized VQ-GAM, per series
  results/external/summary/*.csv             every number quoted in the text
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.style import setup, panel, save, INK, INK2, MUTED, GRID, DOUBLE, MM, MODEL_COL, MODEL_ORDER  # noqa: E402
from src.data import EXTERNAL, load_external, EXT_YEARS  # noqa: E402

setup()
R = ROOT / "results/external"
SUM = R / "summary"
SUM.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "figures"
TAB = ROOT / "results/tables"
TAB.mkdir(parents=True, exist_ok=True)
PROTS = tuple(p for p in ("operational", "conditional")
              if (R / f"inference/{p}/block_bootstrap_relative_differences.csv").exists())
NAME = {"ew_north_east": "North East", "ew_north_west": "North West", "ew_yorkshire": "Yorkshire",
        "ew_east_midlands": "East Midlands", "ew_west_midlands": "West Midlands", "ew_east": "East of England",
        "ew_london": "London", "ew_south_east": "South East", "ew_south_west": "South West", "ew_wales": "Wales",
        "chicago": "Chicago"}
HEAT = {"ew_london": ["2003-08-04", "2003-08-11"], "chicago": ["1995-07-10"]}
LAB = {"VQ-GAM (λ = 0)": "VQ-GAM ($\\lambda=0$)", "sVQ-GAM": "\\textbf{sVQ-GAM}"}


CONTROLS = ["Fourier-GAM (λ = 0)"]          # analysis-only control, not one of the 15 benchmarked models



def _sg(v):
    """Signed one-decimal number without a signed zero."""
    t = f"{v:+.1f}"
    return "0.0" if t in ("+0.0", "-0.0") else t

def preds(p, controls=False):
    P = pd.concat([pd.read_csv(R / f"benchmark/{p}/predictions_{d}.csv", parse_dates=["date"]) for d in EXTERNAL
                   if (R / f"benchmark/{p}/predictions_{d}.csv").exists()])
    return P if controls else P[~P.model.isin(CONTROLS)]


def metrics(p, controls=False):
    M = pd.concat([pd.read_csv(R / f"benchmark/{p}/metrics_{d}.csv") for d in EXTERNAL
                   if (R / f"benchmark/{p}/metrics_{d}.csv").exists()])
    M = M[~M.model.str.contains("_seed")]
    return M if controls else M[~M.model.isin(CONTROLS)]


def bs(p):
    return pd.read_csv(R / f"inference/{p}/block_bootstrap_relative_differences.csv")


def fmt(x, d=1):
    return f"${x:+.{d}f}$".replace("+", "+") if np.isfinite(x) else "--"


# ----------------------------------------------------------------------------------------------- numbers
def summaries():
    out = {}
    for p in PROTS:
        P, M, B = preds(p), metrics(p), bs(p)
        n_fc = P[P.model == "sVQ-GAM"].shape[0]
        crps = B[B.score == "CRPS"]
        tw = crps[crps.comparator == "Fourier-GAM"].set_index("dataset")
        ps = crps[crps.comparator == "P-spline GAM"].set_index("dataset")
        v0 = crps[crps.comparator == "VQ-GAM (λ = 0)"].set_index("dataset")
        # geometric-mean ratio of mean CRPS (model / sVQ-GAM) across the 11 series, and block-wise ranks
        pooled = P.groupby(["dataset", "model"]).crps.mean().unstack()
        ratio = pooled.div(pooled["sVQ-GAM"], axis=0)
        gm = np.exp(np.log(ratio).mean()).sort_values()
        W = M.pivot_table(index=["dataset", "test_year"], columns="model", values="CRPS")
        rank = W.rank(axis=1).mean().sort_values()
        wins_vs_fourier = int((ratio["Fourier-GAM"] > 1).sum())
        # blocks in which the penalty helped
        Wb = W["VQ-GAM (λ = 0)"] / W["sVQ-GAM"]
        cov = P.assign(c=(P.y >= P.lo95) & (P.y <= P.hi95)).groupby("model").c.mean()
        # heat-wave weeks
        hw = []
        for d, weeks in HEAT.items():
            g = P[(P.dataset == d) & P.date.isin(pd.to_datetime(weeks))]
            for m, gg in g.groupby("model"):
                hw.append(dict(protocol=p, dataset=d, model=m, crps=gg.crps.mean(), y=gg.y.sum(), mean=gg["mean"].sum(),
                               covered=int(((gg.y >= gg.lo95) & (gg.y <= gg.hi95)).sum()), n=len(gg)))
        out[p] = dict(n_fc=n_fc, twin=tw, pspl=ps, vq0=v0, gm=gm, rank=rank, wins_vs_fourier=wins_vs_fourier,
                      pen_blocks=(Wb > 1).sum(), n_blocks=len(Wb), cov=cov, hw=pd.DataFrame(hw), ratio=ratio)
        gm.rename("gm_ratio_vs_sVQ").to_csv(SUM / f"gm_ratio_{p}.csv")
        rank.rename("mean_rank").to_csv(SUM / f"ranks_{p}.csv")
        ratio.to_csv(SUM / f"crps_ratio_vs_svq_{p}.csv")
        pd.DataFrame(hw).to_csv(SUM / f"heatwave_{p}.csv", index=False)
        cov.rename("coverage95").to_csv(SUM / f"coverage_{p}.csv")
    return out


# ----------------------------------------------------------------------------------------------- figure
def ts(ax, g, start, end, heat):
    q = g[g.model == "sVQ-GAM"].sort_values("date")
    f = g[g.model == "Fourier-GAM"].sort_values("date")
    r = g[g.model == "P-spline GAM"].sort_values("date")
    for h in heat:
        h = pd.Timestamp(h)
        ax.axvspan(h - pd.Timedelta(days=3.5), h + pd.Timedelta(days=3.5), color="#f2e2a4", lw=0, zorder=0, alpha=0.8)
    ax.fill_between(q.date, q.lo95, q.hi95, color=MODEL_COL["sVQ-GAM"], alpha=0.25, lw=0, step="mid")
    ax.plot(q.date, q.y, color=INK, lw=0.8)
    ax.plot(q.date, q["mean"], color=MODEL_COL["sVQ-GAM"], lw=0.9)
    ax.plot(f.date, f["mean"], color=MODEL_COL["Fourier-GAM"], lw=0.7, ls=(0, (1, 1)))
    ax.plot(r.date, r["mean"], color=MODEL_COL["P-spline GAM"], lw=0.7, ls=(0, (2.2, 1.4)))
    ax.set_xlim(pd.Timestamp(start), pd.Timestamp(end))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_ylabel("Deaths per week")


def forest(ax, S, comparator, title, xl, ci="ci90", show_labels=True, legend=False):
    ax.axvspan(-5, 5, color="#f3efe6", lw=0, zorder=0)
    ax.axvline(0, color=INK2, lw=0.6)
    for p, off, mfc in [("operational", -0.17, None), ("conditional", 0.17, "white")]:
        if p not in S:
            continue
        b = S[p]
        for i, d in enumerate(EXTERNAL):
            if d not in b.index:
                continue
            r_ = b.loc[d]
            lo, hi = r_[f"{ci}_lo"], r_[f"{ci}_hi"]
            col = MODEL_COL.get(comparator, MUTED)
            ax.plot([max(lo, xl[0]), min(hi, xl[1])], [i + off] * 2, color=col, lw=0.9, solid_capstyle="butt")
            ax.plot([np.clip(r_.rel_diff_pct, *xl)], [i + off], "o", ms=2.6, color=col, mfc=col if mfc is None else mfc,
                    mew=0.7)
            if lo < xl[0]:
                ax.annotate("", xy=(xl[0], i + off), xytext=(xl[0] + 0.06 * (xl[1] - xl[0]), i + off),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=0.6, mutation_scale=4))
            if hi > xl[1]:
                ax.annotate("", xy=(xl[1], i + off), xytext=(xl[1] - 0.06 * (xl[1] - xl[0]), i + off),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=0.6, mutation_scale=4))
    ax.set_ylim(len(EXTERNAL) - 0.5, -0.6)
    ax.set_yticks(range(len(EXTERNAL)))
    ax.set_yticklabels([NAME[d] for d in EXTERNAL] if show_labels else [], fontsize=6.2)
    ax.tick_params(axis="y", length=0)
    ax.axhline(len(EXTERNAL) - 1.5, color=MUTED, lw=0.4)
    ax.set_xlim(*xl)
    ax.set_title(title, fontsize=6, pad=2)


def figure(S):
    Pop = preds("operational")
    fig = plt.figure(figsize=(DOUBLE, 150 * MM))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.8, 1.35], hspace=0.36, top=0.92, bottom=0.1)
    top = gs[0].subgridspec(1, 2, wspace=0.22)
    ax = fig.add_subplot(top[0])
    ts(ax, Pop[Pop.dataset == "ew_london"], "2003-01-01", "2004-01-01", HEAT["ew_london"])
    ax.set_title("London, test year 2003", fontsize=6.8, loc="left", pad=3)
    panel(ax, "a", x=-0.13, y=1.08)
    ax = fig.add_subplot(top[1])
    ts(ax, Pop[Pop.dataset == "chicago"], "1995-01-01", "1996-01-01", HEAT["chicago"])
    ax.set_ylabel("")
    ax.set_title("Chicago, test year 1995", fontsize=6.8, loc="left", pad=3)
    panel(ax, "b", x=-0.1, y=1.08)
    handles = [Line2D([], [], color=INK, lw=0.8, label="Observed"),
               Line2D([], [], color=MODEL_COL["sVQ-GAM"], lw=0.9, label="sVQ-GAM, mean"),
               Patch(color=MODEL_COL["sVQ-GAM"], alpha=0.25, lw=0, label="sVQ-GAM, 95% PI"),
               Line2D([], [], color=MODEL_COL["Fourier-GAM"], lw=0.7, ls=(0, (1, 1)), label="Fourier-GAM, mean"),
               Line2D([], [], color=MODEL_COL["P-spline GAM"], lw=0.7, ls=(0, (2.2, 1.4)), label="P-spline GAM, mean"),
               Patch(color="#f2e2a4", alpha=0.8, lw=0, label="Heat-wave weeks")]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.995), fontsize=6.2,
               handlelength=1.6, columnspacing=1.1)
    bot = gs[1].subgridspec(1, 4, wspace=0.2, width_ratios=[1, 1, 1, 1.3])
    specs = [("twin", "Fourier-GAM", "vs Fourier-GAM (90% CI)", (-15, 15), "ci90"),
             ("pspl", "P-spline GAM", "vs P-spline GAM (95% CI)", (-30, 30), "ci95"),
             ("vq0", "VQ-GAM (λ = 0)", "vs VQ-GAM, λ = 0 (95% CI)", (-30, 15), "ci95")]
    for k, (key, comp, title, xl, ci) in enumerate(specs):
        ax = fig.add_subplot(bot[k])
        forest(ax, {p: S[p][key] for p in PROTS}, comp, title, xl, ci=ci, show_labels=(k == 0))
        if k == 1:
            ax.set_xlabel("Difference in mean CRPS, sVQ-GAM vs comparator (%)")
        if k == 0:
            panel(ax, "c", x=-0.62, y=1.03)
    # e: geometric-mean ratio of every model to the sVQ-GAM across the 11 series
    ax = fig.add_subplot(bot[3])
    order = [m for m in MODEL_ORDER if m != "sVQ-GAM" and m in S["operational"]["gm"].index]
    order = sorted(order, key=lambda m: S["operational"]["gm"][m])
    y = np.arange(len(order))
    for p, off, mfc in [("operational", -0.17, None), ("conditional", 0.17, "white")]:
        if p not in S:
            continue
        rr = S[p]["ratio"]
        for i, m in enumerate(order):
            v = rr[m]
            col = MODEL_COL.get(m, MUTED)
            ax.plot([v.quantile(0.25), v.quantile(0.75)], [i + off] * 2, color=col, lw=0.9)
            ax.plot([S[p]["gm"][m]], [i + off], "o", ms=2.6, color=col, mfc=col if mfc is None else mfc, mew=0.7)
    ax.axvline(1, color=INK2, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(order, fontsize=6.2); ax.yaxis.tick_right(); ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(order) - 0.5, -0.6)
    ax.set_xscale("log"); ax.set_xlim(0.85, 2.2)
    ax.set_xticks([0.9, 1, 1.2, 1.5, 2]); ax.set_xticklabels(["0.9", "1", "1.2", "1.5", "2"])
    ax.minorticks_off()
    ax.set_title("All comparators, 11 series", fontsize=6.5, pad=2)
    ax.set_xlabel("CRPS ratio to sVQ-GAM")
    panel(ax, "d", x=-0.05, y=1.03)
    handles = [Line2D([], [], marker="o", color=INK2, ms=3, lw=0.9, label="Operational protocol"),
               Line2D([], [], marker="o", color=INK2, mfc="white", ms=3, lw=0.9, label="Conditional protocol"),
               Patch(color="#f3efe6", label="±5% equivalence margin")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.45, -0.01), fontsize=6.2)
    save(fig, FIG / "fig7_external")


# ----------------------------------------------------------------------------------------------- tables
def table_scores(S):
    order = [m for m in MODEL_ORDER]
    L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Operational protocol} & \multicolumn{3}{c}{Conditional protocol} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Model & CRPS ratio & Mean rank & Coverage & CRPS ratio & Mean rank & Coverage \\", r"\midrule"]
    best = {p: S[p]["rank"].min() for p in PROTS}
    for m in order:
        if m in ("QNN", "Persistence"):
            L.append(r"\midrule")
        cells = [LAB.get(m, m)]
        for p in PROTS:
            g, rk, cv = S[p]["gm"].get(m, np.nan), S[p]["rank"].get(m, np.nan), S[p]["cov"].get(m, np.nan)
            rks = f"{rk:.1f}"
            if np.isclose(rk, best[p]):
                rks = f"\\textbf{{{rks}}}"
            cells += [f"{g:.3f}", rks, f"{cv:.2f}"]
        L.append(" & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "ext_table_scores.tex").write_text("\n".join(L) + "\n")


def table_equivalence(S):
    L = [r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
         r"Protocol & Series & vs Fourier-GAM (90\% CI) & vs P-spline GAM (95\% CI) & vs VQ-GAM, $\lambda=0$ (95\% CI) \\",
         r"\midrule"]
    for p in PROTS:
        for i, d in enumerate(EXTERNAL):
            t, s_, v = S[p]["twin"].loc[d], S[p]["pspl"].loc[d], S[p]["vq0"].loc[d]
            eq = (t.ci90_lo > -5) and (t.ci90_hi < 5)
            c1 = f"{_sg(t.rel_diff_pct)} ({_sg(t.ci90_lo)}, {_sg(t.ci90_hi)})"
            c1 = f"\\textbf{{{c1}}}" if eq else c1
            c2 = f"{_sg(s_.rel_diff_pct)} ({_sg(s_.ci95_lo)}, {_sg(s_.ci95_hi)})"
            c3 = f"{_sg(v.rel_diff_pct)} ({_sg(v.ci95_lo)}, {_sg(v.ci95_hi)})"
            c1, c2, c3 = (c.replace("-", "$-$").replace("+", "+") for c in (c1, c2, c3))
            L.append(f"{p.capitalize() if i == 0 else ''} & {NAME[d]} & {c1} & {c2} & {c3} \\\\")
        if p == "operational":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "ext_table_equivalence.tex").write_text("\n".join(L) + "\n")


def report(S):
    for p in PROTS:
        s = S[p]
        tw = s["twin"]
        n_eq = int(((tw.ci90_lo > -5) & (tw.ci90_hi < 5)).sum())
        print(f"\n=== {p}: {s['n_fc']} forecasts per model")
        print(f"vs Fourier: range {tw.rel_diff_pct.min():+.2f}..{tw.rel_diff_pct.max():+.2f}%, |max| "
              f"{tw.rel_diff_pct.abs().max():.2f}; equivalent {n_eq}/{len(tw)}; Fourier worse in {s['wins_vs_fourier']} series")
        ps = s["pspl"]
        print(f"vs P-spline: range {ps.rel_diff_pct.min():+.1f}..{ps.rel_diff_pct.max():+.1f}; CI95 excl 0 favouring sVQ: "
              f"{int((ps.ci95_hi < 0).sum())}, favouring P-spline {int((ps.ci95_lo > 0).sum())}")
        v0 = s["vq0"]
        print(f"vs VQ0: range {v0.rel_diff_pct.min():+.1f}..{v0.rel_diff_pct.max():+.1f}; CI95 excl 0 (sVQ better): "
              f"{int((v0.ci95_hi < 0).sum())}; blocks penalty helped {s['pen_blocks']}/{s['n_blocks']}")
        print("geometric-mean CRPS ratio vs sVQ-GAM:\n", s["gm"].round(3).to_string())
        print("mean ranks:\n", s["rank"].round(2).to_string())
        print("coverage95:\n", s["cov"].round(3).to_string())
        print("heat waves:\n", s["hw"].round(1).to_string())


if __name__ == "__main__":
    S = summaries()
    report(S)
    if len(PROTS) == 2:
        table_scores(S)
        table_equivalence(S)
    if "nofig" not in sys.argv:
        figure(S)
