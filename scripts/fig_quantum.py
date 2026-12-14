"""Figure 5: circuit-level properties, realizability, trainability, cost and robustness."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.style import setup, panel, save, INK, INK2, MUTED, GRID, DOUBLE, MM, CAT, MODEL_COL, REGION_COL, COHORT_COL

setup()
Q, R, FIG = ROOT / "results/quantum", ROOT / "results/robustness", ROOT / "figures"
VQ, BLUE, NAIVE = MODEL_COL["sVQ-GAM"], CAT[0], MODEL_COL["Naive VQ-GAM"]
MORT_C, LYME_C = COHORT_COL["mid"], REGION_COL["slovenska_bistrica"]

fig = plt.figure(figsize=(DOUBLE, 168 * MM))
_gs = fig.add_gridspec(3, 1, hspace=0.55, left=0.085, right=0.985, top=0.965, bottom=0.065)
_r1 = _gs[0].subgridspec(1, 3, wspace=0.5)
_r2 = _gs[1].subgridspec(1, 3, wspace=0.5)
_r3 = _gs[2].subgridspec(1, 2, width_ratios=[1, 1.62], wspace=0.62)
axes = np.empty((2, 4), dtype=object)
axes[0, 0], axes[0, 1], axes[0, 2] = (fig.add_subplot(_r1[k]) for k in range(3))
axes[0, 3], axes[1, 0], axes[1, 1] = (fig.add_subplot(_r2[k]) for k in range(3))
axes[1, 2], axes[1, 3] = fig.add_subplot(_r3[0]), fig.add_subplot(_r3[1])

# a: Fourier support
ax = axes[0, 0]
A = pd.read_csv(Q / "A_fourier_support.csv")
for cfg, col, off in [("naive N=4 L=1 (Z0)", NAIVE, -0.2), ("VQ-GAM N=3 L=2", VQ, 0.2)]:
    g = A[(A.config == cfg) & (A.omega <= 8)]
    ax.bar(g.omega + off, g.mean_power, width=0.38, color=col, lw=0)
ax.set_xticks(range(0, 9)); ax.set_xlim(-0.6, 8.6); ax.set_ylim(0, 0.34)
ax.set_xlabel("Frequency ω"); ax.set_ylabel("Mean spectral power")
ax.legend(handles=[Line2D([], [], color=NAIVE, lw=4, label="Naive (N=4, L=1)"),
                   Line2D([], [], color=VQ, lw=4, label="VQ-GAM (N=3, L=2)")], fontsize=6.2, loc="upper right",
          handlelength=1.0, frameon=False)
panel(ax, "a", x=-0.36, y=1.04)

# b: Jacobian rank vs bound
ax = axes[0, 1]
D = pd.read_csv(Q / "D_jacobian_rank.csv")
ours = D[D.note.isna()]
ax.plot([0, 20], [0, 20], color=MUTED, lw=0.6, ls=(0, (2, 2)))
ax.scatter(ours.bound_2K_plus_1, ours.rank_max, s=16, color=VQ, edgecolor="white", lw=0.4, zorder=3, label="VQ-GAM smoothers")
o = D[D.note.notna()].iloc[0]
ax.scatter([o.bound_2K_plus_1], [o.rank_max], s=18, marker="s", color=NAIVE, edgecolor="white", lw=0.4, zorder=3,
           label="Naive smoother")
ax.set_xlim(0, 20.5); ax.set_ylim(0, 20.5)
ax.set_xlabel("Bound 2K + 1"); ax.set_ylabel("Jacobian rank")
ax.annotate("VQ-GAM smoothers", (13, 13), xytext=(1.0, 17.5), fontsize=6.2, color=VQ, ha="left",
            arrowprops=dict(arrowstyle="-", color=VQ, lw=0.5, shrinkA=1, shrinkB=3))
ax.annotate("naive smoother", (o.bound_2K_plus_1, o.rank_max), xytext=(9.5, 2.0), fontsize=6.2, color=NAIVE, ha="left",
            va="center", arrowprops=dict(arrowstyle="-", color=NAIVE, lw=0.5, shrinkA=1, shrinkB=3))
panel(ax, "b", x=-0.36, y=1.04)

# c: realizability
ax = axes[0, 2]
if (Q / "F_realizability.csv").exists():
    F = pd.read_csv(Q / "F_realizability.csv")
    cfgs = [(1, 3), (2, 2), (3, 1), (3, 2)]
    for i, (N, L) in enumerate(cfgs):
        for s_, off, mk in [(0.0, -0.17, "o"), (2.0, 0.17, "^")]:
            v = F[(F.N == N) & (F.L == L) & (F.decay_s == s_)].rel_L2_error.values
            jit = np.random.default_rng(i).uniform(-0.06, 0.06, len(v))
            ax.scatter(i + off + jit, v, s=3, color=VQ if (N, L) == (3, 2) else BLUE, marker=mk, lw=0, alpha=0.7)
            ax.plot([i + off - 0.1, i + off + 0.1], [np.median(v)] * 2, color=INK, lw=0.9)
    ax.set_yscale("log"); ax.set_ylim(1e-17, 1e-1)
    ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4]); ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks(range(len(cfgs))); ax.set_xticklabels([f"N={N}\nL={L}" for N, L in cfgs], fontsize=6.2)
    ax.set_ylabel("Relative L$^2$ error")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, ms=2.5, label="flat"),
                       Line2D([], [], marker="^", ls="", color=INK2, ms=2.5, label="decaying")],
              fontsize=6.2, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=False, handletextpad=0.2,
              columnspacing=0.8)
panel(ax, "c", x=-0.4, y=1.04)

# d: expressibility vs entanglement
ax = axes[0, 3]
B = pd.read_csv(Q / "B_expressibility_entanglement.csv")
for _, r in B.iterrows():
    naive = r.config.startswith("naive")
    ax.scatter(r.MW_entanglement_mean, r.expressibility_KL, s=16, marker="s" if naive else "o",
               color=NAIVE if naive else VQ, edgecolor="white", lw=0.4, zorder=3)
lab = {"naive N=4 L=1": ("naive, N=4", (6, -2), "left"), "VQ-GAM N=2 L=2": ("N=2, L=2", (4, 2), "left"),
       "VQ-GAM N=3 L=2": ("N=3, L=1–3", (4, 4), "left"), "VQ-GAM N=4 L=2": ("N=4, L=2", (-4, 4), "right")}
for _, r in B.iterrows():
    if r.config in lab:
        t, off, ha = lab[r.config]
        ax.annotate(t, (r.MW_entanglement_mean, r.expressibility_KL), xytext=off, textcoords="offset points",
                    fontsize=6.2, color=INK2, ha=ha)
ax.set_yscale("log"); ax.set_xlim(0.3, 0.92)
ax.set_xlabel("Entangling capability Q"); ax.set_ylabel("Expressibility (KL to Haar)")
panel(ax, "d", x=-0.4, y=1.04)

# e: gradient variance
ax = axes[1, 0]
C = pd.read_csv(Q / "C_gradient_variance.csv")
for (ro, L), g in C.groupby(["readout", "L"]):
    col = VQ if ro.startswith("local") else BLUE
    ax.plot(g.N, g.grad_var, marker="o" if L == 2 else "s", ms=2.3, lw=0.8, color=col, ls="-" if L == 2 else (0, (2, 1)))
Ns = np.arange(2, 11)
ax.plot(Ns, 0.25 * 2.0 ** (-Ns + 1), color=MUTED, lw=0.7, ls=(0, (1, 1.5)))
ax.axvline(3, color=GRID, lw=3, zorder=0)
ax.set_yscale("log"); ax.set_xlabel("Qubits per circuit N"); ax.set_ylabel(r"Var$[\partial f/\partial\theta]$")
ax.legend(handles=[Line2D([], [], color=VQ, lw=0.8, label="local Z$_0$"), Line2D([], [], color=BLUE, lw=0.8, label="global $Z^{\\otimes N}$"),
                   Line2D([], [], color=INK2, lw=0.8, marker="o", ms=2.3, label="L = 2"),
                   Line2D([], [], color=INK2, lw=0.8, ls=(0, (2, 1)), marker="s", ms=2.3, label="L = 4"),
                   Line2D([], [], color=MUTED, lw=0.7, ls=(0, (1, 1.5)), label="$\\propto 2^{-N}$")],
          fontsize=6.2, loc="lower left", ncol=1, frameon=False)
panel(ax, "e", x=-0.36, y=1.04)

# f: shots
N_ = pd.read_csv(R / "noise_shots.csv")
ax = axes[1, 1]
for name, col in [("low", MORT_C), ("slovenska_bistrica", LYME_C)]:
    g = N_[(N_.dataset == name) & (N_.setting == "shots")].groupby("value").MAE
    ex = N_[(N_.dataset == name) & (N_.setting == "exact")].MAE.iloc[0]
    ax.errorbar(g.mean().index, g.mean() / ex, yerr=g.std() / ex, color=col, marker="o", ms=2.3, lw=0.8, capsize=1.3)
ax.axhline(1, color=INK2, lw=0.5)
ax.set_xscale("log"); ax.set_xlabel("Shots per circuit execution"); ax.set_ylabel("MAE / exact-expectation MAE")
ax.legend(handles=[Line2D([], [], color=MORT_C, marker="o", ms=2.3, lw=0.8, label="Mortality, low alt."),
                   Line2D([], [], color=LYME_C, marker="o", ms=2.3, lw=0.8, label="Lyme, Sl. Bistrica")],
          fontsize=6.2, loc="upper right", frameon=False)
ax.set_ylim(0.88, 1.36)
panel(ax, "f", x=-0.36, y=1.04)

# g: depolarizing noise
ax = axes[1, 2]
for name, col in [("low", MORT_C), ("slovenska_bistrica", LYME_C)]:
    ex = N_[(N_.dataset == name) & (N_.setting == "exact")].MAE.iloc[0]
    for st, ls, mk in [("depolarising (raw)", "-", "o"), ("depolarising (recalibrated)", (0, (2, 1)), "s")]:
        g = N_[(N_.dataset == name) & (N_.setting == st)]
        ax.plot(g.value, g.MAE / ex, color=col, ls=ls, marker=mk, ms=2.3, lw=0.8)
ax.axhline(1, color=INK2, lw=0.5)
ax.set_xscale("log"); ax.set_xlabel("Two-qubit depolarizing p$_2$"); ax.set_ylabel("MAE / noiseless MAE")
ax.legend(handles=[Line2D([], [], color=INK2, lw=0.8, marker="o", ms=2.3, label="raw"),
                   Line2D([], [], color=INK2, lw=0.8, ls=(0, (2, 1)), marker="s", ms=2.3, label="recalibrated")],
          fontsize=6.2, loc="upper left", frameon=False)
panel(ax, "g", x=-0.36, y=1.04)

# h: training wall time
ax = axes[1, 3]
cs = ROOT / "results/cost/cost_by_block.csv"
if cs.exists():
    T = pd.read_csv(cs)
    order = ["sVQ-GAM", "VQ-GAM (λ = 0)", "QNN", "Naive VQ-GAM", "Fourier-GAM", "P-spline GAM", "LSTM", "ARIMAX-DHR", "Quantum kernel (QKRR)"]
    order = [m for m in order if m in set(T.model)]
    for i, m in enumerate(order):
        v = T[T.model == m].train_seconds.values
        ax.scatter(np.clip(v, 0.1, None), np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)),
                   s=3, color=MODEL_COL.get(m, MUTED), lw=0, alpha=0.8)
        ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color=INK, lw=0.9)
    ax.set_xscale("log"); ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=6.2)
    ax.invert_yaxis(); ax.set_xlabel("Training time per block (s, CPU)")
panel(ax, "h", x=-0.42, y=1.04)
save(fig, FIG / "fig5_quantum")
