"""
What the spectral penalty contributes: sVQ-GAM (penalized, lambda by forward
validation) versus the unpenalized VQ-GAM (lambda = 0), same circuits, likelihood and initializations.

Outputs
  results/regularization/roughness_spectra.csv   exact roughness J_D[f_j] and spectral shares per smoother/member
  results/regularization/effective_df.csv        EDF per smoother for both estimators (final conditional windows)
  figures/ed_fig_regularization.{pdf,png}        figure
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.style import CAT, setup, panel, save, MODEL_COL, INK, INK2, MUTED, GRID, DOUBLE, MM, DS_ORDER, DS_NAME
from src.data import get_dataset
from src.analysis import load_vqgam, partial_effect, exact_spectrum
from src.models import effective_df, DELTA

setup()
OUT = ROOT / "results/regularization"
OUT.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "figures"
FOLD = {"low": 2023, "mid": 2023, "high": 2023, "slovenska_bistrica": 2022, "podravje": 2020}
SV, V0 = "sVQ-GAM", "VQ-GAM (λ = 0)"
LAB = {"TM": "Temperature, week t", "TM_l13": "Temperature, weeks t−1…t−3", "season": "Season",
       "pm2_5": "PM$_{2.5}$", "covid_l1": "COVID-19", "t2m_mean": "Temperature", "precip_total": "Precipitation"}


def compute():
    rows, erows = [], []
    for name, year in FOLD.items():
        ds = get_dataset(name, "conditional")
        tr, _ = ds["split"](ds["df"], year)
        D = ds["design"](tr)
        for tag, lab in [("vqgam", SV), ("vqgam0", V0)]:
            qm, P = load_vqgam(name, year, "conditional", tag)
            Z = P["enc"].transform(D["Z"])
            for k, m in enumerate(qm):
                with torch.no_grad():
                    J = m.roughness().numpy()
                for j, f in enumerate(ds["smooth"]):
                    om, pw = exact_spectrum(m, j)
                    tot = pw[1:].sum()
                    rows.append(dict(dataset=name, model=lab, member=k, smoother=f, roughness=J[j],
                                     **{f"share_w{w}": pw[w] / tot for w in range(1, len(pw))}))
            edf = effective_df(qm[0], Z, D["L"] - P["lmu"], D["O"], D["y"], max(P["lam"], 0.0))
            for j, f in enumerate(ds["smooth"]):
                erows.append(dict(dataset=name, model=lab, smoother=f, EDF=edf[j], lam=P["lam"]))
        print(name, "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "roughness_spectra.csv", index=False)
    pd.DataFrame(erows).to_csv(OUT / "effective_df.csv", index=False)


def curves(ax, name, feat, year, ylog=False):
    ds = get_dataset(name, "conditional")
    tr, _ = ds["split"](ds["df"], year)
    j = ds["smooth"].index(feat)
    for tag, lab, ls in [("vqgam0", V0, "-"), ("vqgam", SV, "-")]:
        qm, P = load_vqgam(name, year, "conditional", tag)
        enc = P["enc"]
        lo, hi = np.quantile(tr[feat], [0.005, 0.995])
        x = np.linspace(lo, hi, 200)
        g = DELTA + (np.pi - 2 * DELTA) * (x - enc.lo[j]) / (enc.hi[j] - enc.lo[j])
        for m in qm:
            with torch.no_grad():
                ax.plot(x, np.exp(partial_effect(m, j, g)), color=MODEL_COL[lab], lw=0.7 if tag == "vqgam0" else 0.9,
                        alpha=0.9, ls=ls, zorder=2 if tag == "vqgam0" else 3)
    ax.axhline(1, color=MUTED, lw=0.4, zorder=1)
    if ylog:
        ax.set_yscale("log")


def figure():
    R = pd.read_csv(OUT / "roughness_spectra.csv")
    BS = pd.concat([pd.read_csv(ROOT / f"results/inference/{p}/block_bootstrap_relative_differences.csv")
                    for p in ("operational", "conditional")])
    fig = plt.figure(figsize=(DOUBLE, 128 * MM))
    gs = fig.add_gridspec(2, 1, hspace=0.62, top=0.91, bottom=0.09, left=0.085, right=0.985, height_ratios=[1, 0.95])
    top = gs[0].subgridspec(1, 3, wspace=0.45)
    ax = fig.add_subplot(top[0])
    curves(ax, "low", "TM", 2023)
    ax.set_xlabel("Temperature, week $t$ (°C)"); ax.set_ylabel("Rate ratio")
    ax.set_title("Low altitude", fontsize=6.8, loc="left")
    panel(ax, "a", x=-0.3, y=1.08)
    ax = fig.add_subplot(top[1])
    curves(ax, "slovenska_bistrica", "t2m_mean", 2022, ylog=True)
    ax.set_xlabel("Temperature, month $m$ (°C)"); ax.set_ylabel("Rate ratio")
    ax.set_title("Slovenska Bistrica", fontsize=6.8, loc="left")
    panel(ax, "b", x=-0.3, y=1.08)
    # c: spectral share by frequency, pooled over smoothers and members of all datasets
    ax = fig.add_subplot(top[2])
    cols = [c for c in R.columns if c.startswith("share_w")]
    w = 0.36
    for k, (lab, off) in enumerate([(V0, -w / 2), (SV, w / 2)]):
        v = R[R.model == lab][cols]
        ax.bar(np.arange(1, len(cols) + 1) + off, v.mean().values, width=w, color=MODEL_COL[lab], lw=0, label=lab)
    ax.set_xticks(range(1, len(cols) + 1)); ax.set_xlabel("Frequency ω"); ax.set_ylabel("Mean share of spectral power")
    ax.legend(fontsize=6.2, loc="upper right", frameon=False)
    panel(ax, "c", x=-0.3, y=1.08)
    # d: roughness ratio per smoother, grouped by dataset
    bot = gs[1].subgridspec(1, 2, width_ratios=[1, 1], wspace=0.08)
    ax = fig.add_subplot(bot[0])
    G = R.groupby(["dataset", "smoother", "model"]).roughness.median().unstack()
    ratio = np.log10((G[V0] / G[SV]).dropna())
    kinds = [("season", "Season", "o"), ("TM", "Temperature, week $t$", "s"), ("t2m_mean", "Temperature, month $m$", "s"),
             ("TM_l13", "Temperature, lags 1–3", "^"), ("pm2_5", "PM$_{2.5}$", "D"), ("covid_l1", "COVID-19", "v"),
             ("precip_total", "Precipitation", "P")]
    kc = {k: CAT[i % len(CAT)] for i, (k, _, _) in enumerate(kinds)}
    kc["t2m_mean"] = kc["TM"]
    offs = np.linspace(-0.27, 0.27, 5)
    for i, d in enumerate(DS_ORDER):
        sm = [k for k, _, _ in kinds if (d, k) in ratio.index and not (k == "t2m_mean" and False)]
        for j, k in enumerate(sm):
            mk = dict((a, c) for a, _, c in kinds)[k]
            ax.scatter(ratio[(d, k)], i + offs[j % 5], s=14, marker=mk, color=kc[k], edgecolor="white", lw=0.3, zorder=3)
    for yy in np.arange(0.5, len(DS_ORDER), 1):
        ax.axhline(yy, color="#f2f2f2", lw=0.4, zorder=0)
    ax.axvline(0, color=INK2, lw=0.5)
    ax.set_yticks(range(len(DS_ORDER))); ax.set_yticklabels([DS_NAME[d] for d in DS_ORDER], fontsize=6.5)
    ax.set_ylim(len(DS_ORDER) - 0.5, -0.5); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("log$_{10}$ roughness ratio, λ = 0 vs sVQ-GAM"); ax.set_xlim(-0.3, 7)
    handles = [Line2D([], [], marker=m, ls="", color=kc[k], ms=3.2, label=l) for k, l, m in kinds if k != "t2m_mean"]
    handles[1] = Line2D([], [], marker="s", ls="", color=kc["TM"], ms=3.2, label="Temperature")
    ax.legend(handles=handles, fontsize=6.2, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, frameon=False,
              handletextpad=0.2, labelspacing=0.25, columnspacing=0.8)
    panel(ax, "d", x=-0.36, y=1.2)
    # e: forest plot of relative CRPS difference sVQ-GAM vs VQ-GAM (lambda = 0)
    ax = fig.add_subplot(bot[1], sharey=ax)
    b = BS[(BS.comparator == V0) & (BS.score == "CRPS")]
    for i, d in enumerate(DS_ORDER):
        for p, off, mfc in [("operational", -0.15, None), ("conditional", 0.15, "white")]:
            r = b[(b.dataset == d) & (b.protocol == p)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.plot([r.ci95_lo, r.ci95_hi], [i + off] * 2, color=MODEL_COL[SV], lw=0.9)
            ax.plot([r.rel_diff_pct], [i + off], "o", ms=3, color=MODEL_COL[SV], mfc=mfc or MODEL_COL[SV], mew=0.7)
    ax.axvspan(-5, 5, color="#f3efe6", lw=0, zorder=0)
    ax.axvline(0, color=INK2, lw=0.5)
    for yy in np.arange(0.5, len(DS_ORDER), 1):
        ax.axhline(yy, color="#f2f2f2", lw=0.4, zorder=0)
    ax.tick_params(axis="y", labelleft=False, length=0)
    ax.set_xlabel("Difference in mean CRPS, sVQ-GAM vs λ = 0 (%)")
    ax.legend(handles=[Line2D([], [], marker="o", color=MODEL_COL[SV], ms=3, lw=0.9, label="Operational"),
                       Line2D([], [], marker="o", color=MODEL_COL[SV], mfc="white", ms=3, lw=0.9, label="Conditional")],
              fontsize=6.2, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False)
    panel(ax, "e", x=-0.06, y=1.2)
    fig.legend(handles=[Line2D([], [], color=MODEL_COL[V0], lw=0.8, label="VQ-GAM, λ = 0 (five initializations)"),
                        Line2D([], [], color=MODEL_COL[SV], lw=0.9, label="sVQ-GAM (five initializations)")],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=6.2, frameon=False)
    save(fig, FIG / "ed_fig_regularization")


if __name__ == "__main__":
    if "figonly" not in sys.argv:
        compute()
    figure()
