"""
Figure of the planted-interaction study (synthetic_interaction.py).

(a) Mean CRPS of each bivariate model relative to the additive sVQ-GAM fitted to the same simulated series
    (points, mean over replicates; lines, range), by interaction pattern and strength.
(b) Root-mean-square error of the estimated log mean over the test year (centred), same layout, all four models.
Output: figures/ed_fig_synthetic.pdf/.png
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.style import setup, panel, save, DOUBLE, MM, INK2, MUTED, GRID, MODEL_COL

setup()
S = pd.read_csv(ROOT / "results/synthetic/all_rows.csv")
ref = S[S.model == "Additive sVQ-GAM"].set_index(["pattern", "gamma", "rep"]).CRPS
S["rel"] = [100 * (r.CRPS / ref.loc[(r.pattern, r.gamma, r.rep)] - 1) for r in S.itertuples()]
ORDER = [("none", 0.0), ("smooth", 0.05), ("smooth", 0.1), ("rank-two", 0.1), ("high", 0.1), ("full-rank", 0.05),
         ("full-rank", 0.1)]
LAB = {"none": "None", "smooth": "R1 low", "rank-two": "R2", "high": "R1 high", "full-rank": "Full"}
MODELS = [("Additive sVQ-GAM", "Additive sVQ-GAM", MODEL_COL["sVQ-GAM"], "o"),
          ("sVQ-GAM-2D", "sVQ-GAM-2D (circuit)", "#a8431a", "D"),
          ("Low-rank Fourier-GAM-2D", "Rank-2 Fourier-GAM-2D", MODEL_COL["Fourier-GAM"], "s"),
          ("Fourier-GAM-2D", "Tensor Fourier-GAM-2D", "#0b6b4a", "^")]
cfg = [c for c in ORDER if ((S.pattern == c[0]) & np.isclose(S.gamma, c[1])).any()]

fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 66 * MM), gridspec_kw=dict(wspace=0.32))
for ax, col, ylab, models in [(axes[0], "rel", "Test CRPS relative to additive sVQ-GAM (%)", MODELS[1:]),
                              (axes[1], "rmse_logmu_test", "RMSE of estimated log mean, test year", MODELS)]:
    off = np.linspace(-0.27, 0.27, len(models))
    for k, (m, ml, c, mk) in enumerate(models):
        for i, (pat, g) in enumerate(cfg):
            v = S[(S.model == m) & (S.pattern == pat) & np.isclose(S.gamma, g)][col].values
            if len(v) == 0:
                continue
            ax.plot([i + off[k]] * 2, [v.min(), v.max()], color=c, lw=0.8)
            ax.plot(i + off[k], v.mean(), mk, color=c, ms=3.2, mec="white", mew=0.3,
                    label=ml if i == 0 else None)
    if col == "rel":
        ax.axhline(0, color=INK2, lw=0.6, ls="--")
    for i in range(len(cfg) - 1):
        ax.axvline(i + 0.5, color=GRID, lw=0.5, zorder=0)
    ax.set_xticks(range(len(cfg)))
    ax.set_xticklabels([f"{LAB[p]}\n{g:g}" for p, g in cfg], fontsize=5.8)
    ax.set_xlabel("Interaction pattern and strength $\\gamma$")
    ax.set_ylabel(ylab)
    ax.set_xlim(-0.6, len(cfg) - 0.4)
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), handlelength=1.0, columnspacing=1.4)
panel(axes[0], "a", x=-0.16); panel(axes[1], "b", x=-0.16)
save(fig, ROOT / "figures/ed_fig_synthetic")
print("saved figures/ed_fig_synthetic")
