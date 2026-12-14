"""
Exposure-response functions of the fitted sVQ-GAMs (conditional protocol, final
training window) with moving-block bootstrap bands (from bootstrap_curves.py), exact Fourier spectra
of the trained smoothers, effective degrees of freedom and the shot budget implied by the readout
weights.  Figure 4.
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
from src.style import setup, panel, save, COHORT_COL, REGION_COL, MODEL_COL, INK, INK2, MUTED, GRID, DOUBLE, MM, CAT
from src.data import get_dataset
from src.analysis import load_vqgam, load_pspline, exact_spectrum
from src.models import effective_df

setup()
FIG, OUT = ROOT / "figures", ROOT / "results/interpretation"
OUT.mkdir(parents=True, exist_ok=True)
BOOT = ROOT / "results/bootstrap"
FOLD = {"low": 2023, "mid": 2023, "high": 2023, "slovenska_bistrica": 2022, "podravje": 2020}


def spectra_edf_shots():
    rows, erows, srows = [], [], []
    for name in FOLD:
        ds = get_dataset(name, "conditional")
        qm, P = load_vqgam(name, FOLD[name])
        tr, _ = ds["split"](ds["df"], FOLD[name])
        D = ds["design"](tr)
        Ztr = P["enc"].transform(D["Z"])
        for j, feat in enumerate(ds["smooth"]):
            pw = np.array([exact_spectrum(m, j)[1] for m in qm])
            tot = pw[:, 1:].sum(1, keepdims=True)
            for k in range(1, pw.shape[1]):
                rows.append(dict(dataset=name, smoother=feat, omega=k, share_mean=(pw[:, k:k + 1] / tot).mean(),
                                 share_sd=(pw[:, k:k + 1] / tot).std()))
        w1 = np.array([[m.bank.w[j].abs().sum().item() for j in range(m.bank.p)] for m in qm])
        srows.append(dict(dataset=name, sum_w1_sq=float((w1 ** 2).sum(1).mean()),
                          shots_eps_0_01=float((w1 ** 2).sum(1).mean() / 0.01 ** 2), phi_mean=float(np.mean(P["phi"])),
                          lam=P["lam"]))
        m = qm[0]
        edf = effective_df(m, Ztr, D["L"] - P["lmu"], D["O"], D["y"], P["lam"])
        pmod, PP = load_pspline(name, FOLD[name])
        edf_p = effective_df(pmod, Ztr, D["L"] - P["lmu"], D["O"], D["y"], PP["lam"])
        for j, feat in enumerate(ds["smooth"]):
            erows.append(dict(dataset=name, smoother=feat, EDF_VQGAM=edf[j], EDF_Pspline=edf_p[j], lam_VQ=P["lam"],
                              lam_PS=PP["lam"], max_df=2 * m.bank.K))
        print(name, "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "smoother_spectra.csv", index=False)
    pd.DataFrame(erows).to_csv(OUT / "effective_df.csv", index=False)
    pd.DataFrame(srows).to_csv(OUT / "shot_budget.csv", index=False)


def band(ax, x, F, col, ls="-", alpha=0.2, lw=1.0, fill=True):
    R = np.exp(F)
    if fill:
        ax.fill_between(x, np.percentile(R, 2.5, 0), np.percentile(R, 97.5, 0), color=col, alpha=alpha, lw=0)
    ax.plot(x, np.median(R, 0), color=col, lw=lw, ls=ls)


def figure4():
    fig, axes = plt.subplots(2, 4, figsize=(DOUBLE, 118 * MM),
                             gridspec_kw=dict(wspace=0.42, hspace=0.62, left=0.085, right=0.99, top=0.87, bottom=0.1))
    spec = [("TM", "Temperature (°C)\nweek $t$"), ("TM_l13", "Temperature (°C)\nmean of weeks $t-1$ to $t-3$"),
            ("season", "Week of year"), ("pm2_5", "PM$_{2.5}$ (µg m$^{-3}$)\nweek $t$")]
    for k, (feat, xl) in enumerate(spec):
        ax = axes[0, k]
        for c in ["low", "mid", "high"]:
            A = np.load(BOOT / f"curves_{c}.npz")
            x = A[f"x_{feat}"]
            if feat == "season":
                x = 1 + x / (2 * np.pi) * 52
            band(ax, x, A[f"vq_{feat}"], COHORT_COL[c])
            band(ax, x, A[f"ps_{feat}"], COHORT_COL[c], ls=(0, (2, 1.4)), fill=False, lw=0.7)
        ax.axhline(1, color=MUTED, lw=0.4)
        ax.set_xlabel(xl); ax.set_ylabel("Rate ratio" if k == 0 else "")
        if feat == "season":
            ax.set_xlim(1, 53)
        panel(ax, "abcd"[k], x=-0.3, y=1.04)
    ax = axes[1, 0]
    for c in ["low", "mid", "high"]:
        A = np.load(BOOT / f"curves_{c}.npz")
        x = np.expm1(A["x_covid_l1"])
        band(ax, x, A["vq_covid_l1"], COHORT_COL[c])
        band(ax, x, A["ps_covid_l1"], COHORT_COL[c], ls=(0, (2, 1.4)), fill=False, lw=0.7)
    ax.axhline(1, color=MUTED, lw=0.4)
    ax.set_xlabel("COVID-19 deaths per 10$^5$\nweek $t-1$"); ax.set_ylabel("Rate ratio")
    panel(ax, "e", x=-0.3, y=1.04)
    for k, (feat, xl) in enumerate([("t2m_mean", "Temperature (°C)\nmonth $m$"), ("season", "Month of year")]):
        ax = axes[1, 1 + k]
        for r in ["slovenska_bistrica", "podravje"]:
            A = np.load(BOOT / f"curves_{r}.npz")
            x = A[f"x_{feat}"]
            if feat == "season":
                x = 1 + x / (2 * np.pi) * 12
            band(ax, x, A[f"vq_{feat}"], REGION_COL[r], alpha=0.18)
            band(ax, x, A[f"ps_{feat}"], REGION_COL[r], ls=(0, (2, 1.4)), fill=False, lw=0.7)
        ax.axhline(1, color=MUTED, lw=0.4)
        ax.set_yscale("log")
        ax.set_yticks([0.1, 0.25, 0.5, 1, 2, 4, 10]); ax.set_yticklabels(["0.1", "0.25", "0.5", "1", "2", "4", "10"])
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel(xl); ax.set_ylabel("Rate ratio" if k == 0 else "")
        if feat == "season":
            ax.set_xlim(1, 12.9)
        panel(ax, "fg"[k], x=-0.3, y=1.04)
    ax = axes[1, 3]
    sp = pd.read_csv(OUT / "smoother_spectra.csv")
    s = sp[sp.dataset == "low"]
    feats = ["season", "TM", "TM_l13", "pm2_5", "covid_l1"]
    labs = ["Season", "Temp., week $t$", "Temp., lags 1–3", "PM$_{2.5}$", "COVID-19"]
    w = 0.16
    for i, f in enumerate(feats):
        g = s[s.smoother == f]
        ax.bar(g.omega + (i - 2) * w, g.share_mean, width=w, color=CAT[i], label=labs[i], lw=0)
    ax.set_xlabel("Frequency ω"); ax.set_ylabel("Share of spectral power"); ax.set_xticks(range(1, 7))
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=6.2, handlelength=0.8, loc="upper right", bbox_to_anchor=(1.04, 1.0), frameon=False, handletextpad=0.4)
    panel(ax, "h", x=-0.36, y=1.04)
    handles = [Line2D([], [], color=COHORT_COL[c], lw=1.0, label=n) for c, n in
               [("low", "Low altitude"), ("mid", "Mid altitude"), ("high", "High altitude")]]
    handles += [Line2D([], [], color=REGION_COL[r], lw=1.0, label=n) for r, n in
                [("slovenska_bistrica", "Slovenska Bistrica"), ("podravje", "Podravje")]]
    handles += [Line2D([], [], color=INK2, lw=1.0, label="sVQ-GAM (median, 95% bootstrap band)"),
                Line2D([], [], color=INK2, lw=0.7, ls=(0, (2, 1.4)), label="P-spline GAM (median)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=6.2,
               handlelength=1.5, columnspacing=0.9)
    save(fig, FIG / "fig4_interpretation")


if __name__ == "__main__":
    if "figonly" not in sys.argv:
        spectra_edf_shots()
    figure4()
