"""
Descriptive statistics, time-series diagnostics, and the data and diagnostics figures.
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from matplotlib.patches import Patch
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import STL
from statsmodels.nonparametric.smoothers_lowess import lowess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.style import setup, panel, save, COHORT_COL, REGION_COL, INK, INK2, MUTED, GRID, DOUBLE, SINGLE, MM
from src.data import load_cohort, load_lyme

setup()
FIG, RES = ROOT / "figures", ROOT / "results/eda"
FIG.mkdir(exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
COH = ["low", "mid", "high"]
CNAME = {"low": "Low (<300 m)", "mid": "Mid (300–800 m)", "high": "High (≥800 m)"}
WAVES = [("2020-03-02", "2020-05-11", "W1"), ("2020-10-05", "2020-12-14", "W2"),
         ("2021-02-01", "2021-04-26", "W3"), ("2021-11-29", "2022-01-31", "W5"), ]


def raw_cohort(c):
    return pd.read_csv(ROOT / f"data/processed/cohort_weekly_{c}.csv", parse_dates=["date"])


def diagnostics():
    rows = []
    for c in COH:
        d = raw_cohort(c)
        y = d.rate.values
        adf = adfuller(y, autolag="AIC")
        kp = kpss(y, regression="c", nlags="auto")
        lb = acorr_ljungbox(y, lags=[52], return_df=True)
        sw = stats.shapiro(y)
        stl = STL(pd.Series(y, index=d.date), period=52, robust=True).fit()
        Fs = max(0, 1 - np.var(stl.resid) / np.var(stl.resid + stl.seasonal))
        Ft = max(0, 1 - np.var(stl.resid) / np.var(stl.resid + stl.trend))
        pre = d[d.date < "2020-03-01"]
        win = pre[pre.week.isin(list(range(1, 10)) + [52, 53])].rate.mean()
        summ = pre[pre.week.between(23, 35)].rate.mean()
        rho_T = stats.spearmanr(d.TM, d.rate).statistic
        rho_pm = stats.spearmanr(d.pm2_5, d.rate).statistic
        rho_cov = stats.spearmanr(d.covid_rate, d.rate).statistic
        rows.append(dict(cohort=c, n_weeks=len(d), mean=y.mean(), sd=y.std(ddof=1), cv=y.std() / y.mean(),
                         skew=stats.skew(y), kurtosis=stats.kurtosis(y),
                         adf_stat=adf[0], adf_p=adf[1], kpss_stat=kp[0], kpss_p=kp[1],
                         ljungbox52_stat=lb.lb_stat.iloc[0], ljungbox52_p=lb.lb_pvalue.iloc[0],
                         shapiro_W=sw.statistic, shapiro_p=sw.pvalue,
                         stl_seasonal_strength=Fs, stl_trend_strength=Ft,
                         winter_summer_ratio_prepandemic=win / summ,
                         spearman_rate_TM=rho_T, spearman_rate_pm25=rho_pm, spearman_rate_covid=rho_cov,
                         rate_mean_prepandemic=d[d.period == "pre-pandemic"].rate.mean(),
                         rate_mean_pandemic=d[d.period == "pandemic"].rate.mean(),
                         rate_mean_postacute=d[d.period == "post-acute"].rate.mean()))
    T = pd.DataFrame(rows)
    # between-cohort comparison of pre-pandemic weekly rates (paired by week)
    P = pd.concat([raw_cohort(c).set_index("date").rate.rename(c) for c in COH], axis=1)
    P = P[P.index < "2020-03-01"]
    fr = stats.friedmanchisquare(P["low"], P["mid"], P["high"])
    T.to_csv(RES / "timeseries_diagnostics.csv", index=False)
    with open(RES / "between_cohort_tests.json", "w") as f:
        json.dump({"friedman_prepandemic_chi2": fr.statistic, "friedman_p": fr.pvalue,
                   "wilcoxon_high_vs_low_p": stats.wilcoxon(P["high"], P["low"]).pvalue,
                   "median_diff_high_minus_low": float(np.median(P["high"] - P["low"]))}, f, indent=1)
    # Lyme
    L = []
    for r in ["slovenska_bistrica", "podravje"]:
        d = load_lyme(r)
        L.append(dict(region=r, n_months=len(d) + 1, start=str(d.date.min().date()), end=str(d.date.max().date()),
                      mean_cases=d.cases.mean(), sd=d.cases.std(), var_mean_ratio=d.cases.var() / d.cases.mean(),
                      zero_share=(d.cases == 0).mean(), max=d.cases.max(),
                      spearman_cases_t2m=stats.spearmanr(d.cases, d.t2m_mean).statistic,
                      spearman_cases_precip=stats.spearmanr(d.cases, d.precip_total).statistic))
    pd.DataFrame(L).to_csv(RES / "lyme_summary.csv", index=False)
    print(T.T); print(pd.DataFrame(L).T)
    return T


def france_map(ax):
    gj = json.load(open(ROOT / "data/raw/france_departements.geojson"))
    ins = json.load(open(ROOT / "data/raw/insee_dept_to_nuts3.json"))
    asg = pd.read_csv(ROOT / "data/processed/nuts3_cohort_assignment.csv").set_index("nuts3_code").cohort
    patches, cols = [], []
    for ft in gj["features"]:
        code = ft["properties"]["code"]
        coh = asg.get(ins.get(code, ""), None)
        geom = ft["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            xy = np.array(poly[0])
            xy[:, 0] = xy[:, 0] * np.cos(np.deg2rad(46.5))
            patches.append(Polygon(xy, closed=True))
            cols.append(COHORT_COL[coh] if isinstance(coh, str) else "#ffffff")
    ax.add_collection(PatchCollection(patches, facecolor=cols, edgecolor="#9a9a9a", linewidth=0.2))
    ax.autoscale_view(); ax.set_aspect("equal"); ax.axis("off")


def figure1(T):
    fig = plt.figure(figsize=(DOUBLE, 172 * MM))
    gs0 = fig.add_gridspec(3, 1, height_ratios=[1.25, 1.0, 0.62], hspace=0.42, top=0.975, bottom=0.05)
    top = gs0[0].subgridspec(1, 2, width_ratios=[0.78, 2.0], wspace=0.16)
    mid = gs0[1].subgridspec(1, 3, width_ratios=[1, 1, 1.0], wspace=0.62)
    bot = gs0[2].subgridspec(1, 2, wspace=0.18)
    # a: map
    ax = fig.add_subplot(top[0]); france_map(ax)
    panel(ax, "a", x=-0.02, y=1.0)
    handles = [Patch(facecolor=COHORT_COL[c], edgecolor="none", label=CNAME[c]) for c in COH]
    handles.append(Patch(facecolor="white", edgecolor="#9a9a9a", lw=0.4, label="Not included"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=1, fontsize=6.2,
              handlelength=1.0, handletextpad=0.4, labelspacing=0.3)
    # b: mortality series + COVID-19 strip
    gb = top[1].subgridspec(2, 1, height_ratios=[1, 0.36], hspace=0.08)
    ax = fig.add_subplot(gb[0]); panel(ax, "b", x=-0.09, y=1.0)
    for s_, e_, lab in WAVES:
        ax.axvspan(pd.Timestamp(s_), pd.Timestamp(e_), color=GRID, lw=0, zorder=0)
    for c in COH:
        d = raw_cohort(c)
        ax.plot(d.date, d.rate, color=COHORT_COL[c], lw=0.75, label=CNAME[c], zorder=2 if c != "high" else 3)
    ax.set_ylabel("Deaths per 10$^5$ per week")
    ax.set_xlim(pd.Timestamp("2018-01-01"), pd.Timestamp("2024-01-01"))
    ax.set_ylim(13.5, 38.5)
    ax.legend(loc="upper left", ncol=3, handlelength=1.2, columnspacing=1.0, fontsize=6.2, bbox_to_anchor=(0.0, 1.02))
    ax.tick_params(labelbottom=False)
    ax2 = fig.add_subplot(gb[1], sharex=ax)
    d = raw_cohort("low")
    for k, (s_, e_, lab) in enumerate(WAVES):
        ax2.axvspan(pd.Timestamp(s_), pd.Timestamp(e_), color=GRID, lw=0, zorder=0)
    ax2.fill_between(d.date, 0, d.covid_rate, color=INK2, lw=0, step="mid")
    ymax = d.covid_rate.max() * 1.45
    ax2.set_ylim(0, ymax)
    for k, (s_, e_, lab) in enumerate(WAVES):
        ax2.text(pd.Timestamp(s_) + (pd.Timestamp(e_) - pd.Timestamp(s_)) / 2, ymax * 0.97, str(k + 1),
                 ha="center", va="top", fontsize=6.2, color=INK2)
    ax2.set_ylabel("COVID-19\ndeaths per 10$^5$", fontsize=6.5)
    ax2.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator())
    ax2.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
    # c: seasonal profile
    ax = fig.add_subplot(mid[0]); panel(ax, "c", x=-0.32, y=1.04)
    for c in COH:
        d = raw_cohort(c)
        g = d[d.period == "pre-pandemic"].groupby("week").rate
        ax.fill_between(g.min().index, g.min().values, g.max().values, color=COHORT_COL[c], alpha=0.18, lw=0)
        ax.plot(g.median().index, g.median().values, color=COHORT_COL[c], lw=0.9)
    ax.set_xlabel("ISO week"); ax.set_ylabel("Deaths per 10$^5$ per week"); ax.set_xlim(1, 52)
    ax.set_title("2018–2019 (pre-pandemic)", fontsize=6.8, loc="left")
    # d: temperature-mortality
    ax = fig.add_subplot(mid[1]); panel(ax, "d", x=-0.32, y=1.04)
    for c in COH:
        d = raw_cohort(c)
        d = d[d.period != "pandemic"]
        ax.scatter(d.TM, d.rate, s=2, color=COHORT_COL[c], alpha=0.5, lw=0)
        lw_ = lowess(d.rate, d.TM, frac=0.4)
        ax.plot(lw_[:, 0], lw_[:, 1], color=COHORT_COL[c], lw=1.1)
    ax.set_xlabel("Weekly mean temperature (°C)"); ax.set_ylabel("Deaths per 10$^5$ per week")
    ax.set_title("Non-pandemic weeks", fontsize=6.8, loc="left")
    # f: correlations
    ax = fig.add_subplot(mid[2]); panel(ax, "e", x=-0.62, y=1.04)
    feats = ["TM", "TN", "TX", "TAMPLI", "DG", "RR", "FFM", "pm2_5", "pm10", "covid_rate", "pop65_share"]
    lab = ["T mean", "T min", "T max", "T range", "Frost min", "Precip.", "Wind", "PM$_{2.5}$", "PM$_{10}$", "COVID-19",
           "Share 65+"]
    M = np.array([[stats.spearmanr(raw_cohort(c)[f], raw_cohort(c).rate).statistic for c in COH] for f in feats])
    ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks(range(len(feats))); ax.set_yticklabels(lab, fontsize=6.2)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Low", "Mid", "High"], fontsize=6.2)
    for i in range(M.shape[0]):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=5.6,
                    color="white" if abs(M[i, j]) > 0.55 else INK)
    ax.set_title("Spearman ρ with weekly rate", fontsize=6.8, loc="left")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    # f: Lyme series, side by side
    for k, r in enumerate(["slovenska_bistrica", "podravje"]):
        a = fig.add_subplot(bot[k])
        d = load_lyme(r)
        a.bar(d.date, d.cases, width=24, color=REGION_COL[r], lw=0)
        a.text(0.01, 0.97, {"slovenska_bistrica": "Slovenska Bistrica", "podravje": "Podravje"}[r],
               transform=a.transAxes, fontsize=6.5, va="top", ha="left", color=INK2)
        a.set_xlim(d.date.min() - pd.Timedelta(days=20), d.date.max() + pd.Timedelta(days=20))
        a.set_ylabel("Lyme cases per month" if k == 0 else "")
        a.set_ylim(0, d.cases.max() * 1.25)
        a.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator())
        a.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
        if k == 0:
            panel(a, "f", x=-0.12, y=1.0)
    save(fig, FIG / "fig1_data")


def ed_fig_diagnostics():
    fig, axes = plt.subplots(3, 4, figsize=(DOUBLE, 112 * MM), sharex="col",
                             gridspec_kw=dict(hspace=0.22, wspace=0.42, left=0.11, right=0.985, top=0.93, bottom=0.08))
    titles = ["STL trend", "STL seasonal", "STL remainder", "ACF and PACF"]
    for i, c in enumerate(COH):
        d = raw_cohort(c)
        y = d.rate.values
        stl = STL(pd.Series(y, index=d.date), period=52, robust=True).fit()
        axes[i, 0].plot(d.date, stl.trend, color=COHORT_COL[c])
        axes[i, 0].set_ylabel(CNAME[c] + "\n(deaths per 10$^5$)", fontsize=6.5)
        axes[i, 1].plot(d.date, stl.seasonal, color=COHORT_COL[c], lw=0.7)
        axes[i, 2].plot(d.date, stl.resid, color=COHORT_COL[c], lw=0.6); axes[i, 2].axhline(0, color=MUTED, lw=0.4)
        a = axes[i, 3]
        ac = acf(y, nlags=60); pc = pacf(y, nlags=30)
        a.axhspan(-1.96 / np.sqrt(len(y)), 1.96 / np.sqrt(len(y)), color=GRID, lw=0)
        a.vlines(np.arange(61), 0, ac, color=COHORT_COL[c], lw=0.8, label="ACF")
        a.plot(np.arange(31) + 0.35, pc, "o", ms=1.6, color=INK2, label="PACF")
        a.set_ylim(-0.7, 1.08)
        if i == 0:
            a.legend(loc="upper right", fontsize=6.2, ncol=2, handlelength=1.0, columnspacing=0.8,
                     bbox_to_anchor=(1.02, 1.32), frameon=False)
    for k, a in enumerate(axes[0]):
        a.set_title(titles[k], fontsize=7, loc="left", pad=4)
        panel(a, "abcd"[k], x=-0.3, y=1.16)
    for a in axes[2, :3]:
        a.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator(2))
        a.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
    axes[2, 3].set_xlabel("Lag (weeks)")
    save(fig, FIG / "ed_fig1_timeseries_diagnostics")


if __name__ == "__main__":
    T = diagnostics()
    figure1(T)
    ed_fig_diagnostics()
