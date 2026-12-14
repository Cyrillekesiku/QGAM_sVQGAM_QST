"""
Large-sample bootstrap of the exposure-response functions.

The direct bootstrap of the sVQ-GAM (bootstrap_curves.py) refits the circuit model 30 times per
mortality stratum and 60 times per Lyme region, which is costly in exact simulation.  By corollary 1 and
proposition 4 of the article, for a given smoothing parameter the penalized circuit model and the Fourier-GAM
estimate the same functions (fitted curves agreed to 0.007 on the log rate-ratio scale).  This script
therefore draws B = 1000 moving-block bootstrap replicates of each final training window and refits the
Fourier-GAM with the smoothing parameter selected for the sVQ-GAM (one random initialization per replicate),
using the same block scheme and case-weight construction as bootstrap_curves.py.  The P-spline GAM keeps
the 100 replicates of bootstrap_curves.py.

Usage:  python scripts/bootstrap_surrogate.py low mid ...   (then: ... summary)
Outputs: results/bootstrap/curves1000_<dataset>.npz and results/bootstrap/summaries_1000.csv
"""
import sys
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.data import get_dataset
from src.models import FourierBank, PSplineBank, fit_additive, DELTA
from src.analysis import partial_effect

OUT = ROOT / "results/bootstrap"
FINAL = {"low": 2023, "mid": 2023, "high": 2023, "slovenska_bistrica": 2022, "podravje": 2020}
B = 1000


def block_weights(n, block, rng):
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=nb)
    idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
    return np.bincount(idx, minlength=n).astype(float)


def grids(ds, tr, enc, n=161):
    G = {}
    for j, f in enumerate(ds["smooth"]):
        if ds["cyclic"][j]:
            x = np.linspace(0, 2 * np.pi, n); g = x
        else:
            lo, hi = np.quantile(tr[f], [0.005, 0.995])
            x = np.linspace(lo, hi, n)
            g = DELTA + (np.pi - 2 * DELTA) * (x - enc.lo[j]) / (enc.hi[j] - enc.lo[j])
        G[f] = (x, g)
    return G


def run(name):
    ds = get_dataset(name, "conditional")
    year = FINAL[name]
    tr, _ = ds["split"](ds["df"], year)
    D = ds["design"](tr)
    P = pickle.load(open(ROOT / f"results/models/conditional/vqgam_{name}_{year}.pkl", "rb"))
    PP = pickle.load(open(ROOT / f"results/models/conditional/pspline_{name}_{year}.pkl", "rb"))
    enc, lmu, doms = P["enc"], P["lmu"], P["doms"]
    Z = enc.transform(D["Z"]); L = D["L"] - lmu
    G = grids(ds, tr, enc)
    block = 26 if ds["kind"] == "mort" else 12
    rng = np.random.default_rng(31)
    res = {f"fo_{f}": [] for f in ds["smooth"]}
    for b in range(B):
        w = block_weights(len(D["y"]), block, rng)
        m, _ = fit_additive(FourierBank(Z.shape[1], 6, seed=1000 + b), Z, L, D["O"], D["y"], doms, P["lam"],
                            epochs=700, weights=w)
        for j, f in enumerate(ds["smooth"]):
            res[f"fo_{f}"].append(partial_effect(m, j, G[f][1]))
        if b % 50 == 0:
            print(name, "replicate", b, flush=True)
    np.savez(OUT / f"curves1000_{name}.npz", **{k: np.array(v) for k, v in res.items()},
             **{f"x_{f}": G[f][0] for f in ds["smooth"]}, **{f"obs_{f}": tr[f].values for f in ds["smooth"]})


def summaries(A, mk):
    """Same summary quantities as bootstrap_curves.py."""
    out = []
    def ci(v):
        v = np.asarray(v)
        return np.median(v), np.percentile(v, 2.5), np.percentile(v, 97.5), len(v)
    if "x_TM" in A:
        x, F = A["x_TM"], A[f"{mk}_TM"]
        p99 = np.quantile(A["obs_TM"], 0.99)
        out.append(("RR heat, P99 vs minimum (same week)", ci([np.exp(np.interp(p99, x, f) - f.min()) for f in F])))
        out.append(("MMT (°C)", ci([x[np.argmin(f)] for f in F])))
        x2, F2 = A["x_TM_l13"], A[f"{mk}_TM_l13"]
        q01 = np.quantile(A["obs_TM_l13"], 0.01)
        out.append(("RR cold, P1 vs minimum (weeks t-1..t-3)", ci([np.exp(np.interp(q01, x2, f) - f.min()) for f in F2])))
        xc, FC = A["x_covid_l1"], A[f"{mk}_covid_l1"]
        out.append(("RR COVID-19, 5 vs 0 deaths/1e5",
                    ci([np.exp(np.interp(np.log1p(5.0), xc, f) - np.interp(0.0, xc, f)) for f in FC])))
        out.append(("Seasonal amplitude (max/min)", ci([np.exp(f.max() - f.min()) for f in A[f"{mk}_season"]])))
        xp, FP = A["x_pm2_5"], A[f"{mk}_pm2_5"]
        p10, p90 = np.quantile(A["obs_pm2_5"], [0.1, 0.9])
        out.append(("RR PM2.5, P90 vs P10", ci([np.exp(np.interp(p90, xp, f) - np.interp(p10, xp, f)) for f in FP])))
    else:
        x, F = A["x_t2m_mean"], A[f"{mk}_t2m_mean"]
        lo_, hi_ = max(0, x.min()), min(20, x.max())
        out.append((f"RR temperature, {hi_:.0f} vs {lo_:.0f} °C",
                    ci([np.exp(np.interp(hi_, x, f) - np.interp(lo_, x, f)) for f in F])))
        out.append(("Seasonal amplitude (max/min)", ci([np.exp(f.max() - f.min()) for f in A[f"{mk}_season"]])))
    return out


def summarise():
    rows = []
    for name in FINAL:
        for fname, models in [(f"curves1000_{name}.npz", [("fo", "Fourier-GAM, sVQ-GAM lambda (B=1000)")]),
                              (f"curves_{name}.npz", [("vq", "sVQ-GAM, direct"), ("ps", "P-spline GAM")])]:
            p = OUT / fname
            if not p.exists():
                continue
            A = dict(np.load(p))
            for mk, ml in models:
                for q, (med, lo, hi, n) in summaries(A, mk):
                    rows.append(dict(dataset=name, model=ml, quantity=q, median=med, ci_lo=lo, ci_hi=hi, B=n))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "summaries_1000.csv", index=False)
    print(T.round(3).to_string())


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "summary":
        summarise()
    else:
        for nm in args:
            run(nm)
        summarise()
