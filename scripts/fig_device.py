"""
Figure of the device-calibrated noise analysis (results of device_noise.py).

(a) one fitted smoother (Slovenska Bistrica, temperature, first ensemble member) evaluated exactly, directly on the
    FakeTorino noise model at 41 inputs, and from its 13 nodes (raw and readout-mitigated);
(b) forecast CRPS relative to exact evaluation for every case, device, evaluation strategy and post-processing;
(c) circuit executions needed to evaluate a fitted model for one test year.
"""
import os
import sys
from pathlib import Path


def _preload_gomp():
    if sys.platform.startswith("linux") and "LD_PRELOAD" not in os.environ:
        import importlib.util
        spec = importlib.util.find_spec("torch")
        lib = Path(spec.origin).parent / "lib/libgomp.so.1" if spec else None
        if lib is not None and lib.exists():
            os.environ["LD_PRELOAD"] = str(lib)
            os.execv(sys.executable, [sys.executable] + sys.argv)


_preload_gomp()
import math  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import qiskit_aer  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.style import setup, panel, save, INK, INK2, MUTED, GRID, DOUBLE, MM, CAT  # noqa: E402
from src.analysis import load_vqgam  # noqa: E402
from src.qsim import RT  # noqa: E402

setup()
D = pd.read_csv(ROOT / "results/device/device_noise.csv")
CASE = {"low": "Mortality, low altitude, 2023", "slovenska_bistrica": "Lyme borreliosis, Sl. Bistrica, 2022",
        "ew_london": "Mortality, London, 2006 (operational)"}
SHORT = {"low": "Low altitude\n2023", "slovenska_bistrica": "Sl. Bistrica\n2022", "ew_london": "London\n2006"}
POST = ["raw", "readout-mitigated", "mitigated + recalibrated"]
DEV_COL = {"Torino": CAT[0], "Brisbane": CAT[1]}


def smoother_curve(ax):
    from qiskit_ibm_runtime.fake_provider import FakeTorino
    spec = __import__("importlib.util").util.spec_from_file_location("devnoise", ROOT / "scripts/device_noise.py")
    src = open(spec.origin).read().split("if __name__")[0].replace("_preload_gomp()\n", "")
    ns = {"__file__": str(spec.origin), "__name__": "devnoise"}
    exec(compile(src, spec.origin, "exec"), ns)
    models, P = load_vqgam("slovenska_bistrica", 2022, "conditional")
    m = models[0]
    j = 1                                                    # temperature smoother
    th, w = m.bank.theta.detach().numpy()[j], m.bank.w.detach().numpy()[j]
    N, L, K = P["N"], P["L"], P["K"]
    n = 2 * K + 1
    a, b = P["doms"][j]
    grid = np.linspace(a, b, 41)
    with torch.no_grad():
        Z = torch.zeros(400, P["p"], dtype=RT)
        fine = np.linspace(a, b, 400)
        Z[:, j] = torch.tensor(fine)
        exact = m.bank(Z)[:, j].numpy()
    dev = ns["Device"](FakeTorino(), 4096, seed=5)
    nodes = 2 * math.pi * np.arange(n) / n
    ez_d, P_d = dev.run([ns["smoother_circuit"](x, th, N, L) for x in grid], N)
    ez_n, P_n = dev.run([ns["smoother_circuit"](x, th, N, L) for x in nodes], N)
    ez_nm = ns["mitigate"](P_n, dev.readout_inverse(N), N)
    rec = ns["eval_trig"](np.fft.fft(ez_n @ w) / n, fine)
    rec_m = ns["eval_trig"](np.fft.fft(ez_nm @ w) / n, fine)
    ax.plot(fine, exact - exact.mean(), color=INK, lw=1.0, label="Exact")
    ax.plot(grid, ez_d @ w - rec.mean(), "o", ms=1.8, color=CAT[0], mfc="white", mew=0.5, label="Direct, raw (41 circuits)")
    ax.plot(fine, rec - rec.mean(), color=CAT[0], lw=0.8, ls=(0, (2, 1.2)), label="13 nodes, raw")
    ax.plot(fine, rec_m - rec_m.mean(), color=CAT[2], lw=0.8, label="13 nodes, readout-mitigated")
    ax.set_xlim(a, b)
    ax.set_xlabel("Encoded temperature angle $\\tilde x$")
    ax.set_ylabel("$f_j(\\tilde x)-\\bar f_j$ (log scale)")
    ax.legend(fontsize=6.2, loc="lower right", handlelength=1.6)
    ax.set_title("Temperature smoother, Sl. Bistrica, FakeTorino", fontsize=6, pad=2)


def scores(ax):
    cases = [c for c in CASE if c in set(D.dataset)]
    xt, xl = [], []
    x = 0
    for c in cases:
        g = D[D.dataset == c]
        ref = g[(g.device == "exact") & (g.post == "recalibrated")].rel_CRPS
        for strat in ["nodes", "direct"]:
            for dv in ["Torino", "Brisbane"]:
                h = g[(g.device == dv) & (g.strategy == strat)].groupby("post").rel_CRPS.agg(["mean", "min", "max"])
                for k, post in enumerate(POST):
                    if post not in h.index:
                        continue
                    xx = x + (k - 1) * 0.22
                    if h.loc[post, "max"] > h.loc[post, "min"]:          # range over repetitions (node strategy)
                        ax.plot([xx, xx], [h.loc[post, "min"], h.loc[post, "max"]], color=DEV_COL[dv], lw=0.7)
                    ax.plot([xx], [h.loc[post, "mean"]], ["o", "s", "D"][k], ms=3,
                            color=DEV_COL[dv], mfc=DEV_COL[dv] if k == 0 else "white", mew=0.7)
                xt.append(x); xl.append(f"{strat}\n{dv}")
                x += 1.25
        if len(ref):
            ax.plot([x - 5.4, x - 0.7], [ref.iloc[0]] * 2, color=MUTED, lw=0.7, ls=(0, (2, 1.5)))
        x += 0.9
    ax.axhline(1, color=INK2, lw=0.6)
    ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=6.2)
    ax.set_ylabel("CRPS relative to exact evaluation")
    pos = 0
    for c in cases:
        ax.text(pos + 1.875, 1.0, CASE[c], transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.2,
                color=INK2)
        pos += 5.9
    handles = [Line2D([], [], marker=["o", "s", "D"][k], ls="", color=INK2, mfc=INK2 if k == 0 else "white", ms=3,
                      label=p) for k, p in enumerate(POST)]
    handles.append(Line2D([], [], color=MUTED, lw=0.7, ls=(0, (2, 1.5)), label="exact + recalibration"))
    ax.legend(handles=handles, fontsize=6.2, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)


def circuits(ax):
    cases = [c for c in CASE if c in set(D.dataset)]
    for i, c in enumerate(cases):
        g = D[(D.dataset == c) & (D.device == "Torino") & (D.post == "raw")].groupby("strategy").circuits.first().to_frame()
        for k, (s, col) in enumerate([("direct", MUTED), ("nodes", CAT[2])]):
            ax.bar(i + (k - 0.5) * 0.36, g.loc[s, "circuits"], width=0.34, color=col, lw=0)
            ax.text(i + (k - 0.5) * 0.36, g.loc[s, "circuits"] * 1.15, f"{int(g.loc[s, 'circuits']):,}".replace(",", " "),
                    ha="center", va="bottom", fontsize=5.6, color=INK2)
    ax.set_yscale("log"); ax.set_ylim(50, 2e5)
    ax.set_xticks(range(len(cases))); ax.set_xticklabels([SHORT[c] for c in cases], fontsize=6.2)
    ax.set_ylabel("Circuit executions per model")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=MUTED), plt.Rectangle((0, 0), 1, 1, color=CAT[2])],
              labels=["direct", "13 nodes"], fontsize=6.2, loc="upper left", ncol=2)


if __name__ == "__main__":
    fig = plt.figure(figsize=(DOUBLE, 125 * MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], height_ratios=[1, 1.05], wspace=0.3, hspace=0.55,
                          bottom=0.13, top=0.95)
    ax = fig.add_subplot(gs[0, 0]); smoother_curve(ax); panel(ax, "a", x=-0.15, y=1.05)
    ax = fig.add_subplot(gs[0, 1]); circuits(ax); panel(ax, "b", x=-0.2, y=1.05)
    ax = fig.add_subplot(gs[1, :]); scores(ax); panel(ax, "c", x=-0.06, y=1.08)
    save(fig, ROOT / "figures/fig8_device")
