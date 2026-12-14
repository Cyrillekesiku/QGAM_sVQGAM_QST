"""
Sampling uncertainty of the fitted exposure-response functions.

Moving-block bootstrap of the training series (block length 26 weeks for mortality, 12 months for
Lyme borreliosis): each replicate draws blocks of consecutive periods with replacement and refits the
model with the resulting bootstrap counts as likelihood case weights (the structural predictor is
evaluated on the original series, so the AR(1) term always uses the true predecessor). The smoothing
parameter is held at the value selected in the benchmark.  Models: sVQ-GAM (one random
initialization per replicate, which also propagates optimization variability) and the P-spline twin.
Conditional protocol, final training window of each dataset (mortality <=2022, Slovenska Bistrica
<=2021, Podravje <=2019).

Outputs: results/bootstrap/curves_<dataset>.npz and summaries.csv (rate-ratio summaries with 95% CI).
"""
import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.data import get_dataset
from src.models import QuantumBank, PSplineBank, fit_additive, DELTA
from src.analysis import partial_effect

OUT = ROOT / "results/bootstrap"
OUT.mkdir(parents=True, exist_ok=True)
FINAL = {"low": 2023, "mid": 2023, "high": 2023, "slovenska_bistrica": 2022, "podravje": 2020}
NB = {"mort": 30, "lyme": 60}
NB_PSPLINE = 100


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
    rng = np.random.default_rng(3)
    res = {f"{m}_{f}": [] for m in ("vq", "ps") for f in ds["smooth"]}
    nboot = NB[ds["kind"]]
    for b in range(max(nboot, NB_PSPLINE)):
        w = block_weights(len(D["y"]), block, rng)
        if b < nboot:
            m, _ = fit_additive(QuantumBank(Z.shape[1], P["N"], P["L"], seed=100 + b), Z, L, D["O"], D["y"], doms,
                                P["lam"], epochs=700, weights=w)
            for j, f in enumerate(ds["smooth"]):
                res[f"vq_{f}"].append(partial_effect(m, j, G[f][1]))
        m, _ = fit_additive(PSplineBank(Z.shape[1], doms, ds["cyclic"]), Z, L, D["O"], D["y"], doms, PP["lam"],
                            epochs=700, weights=w)
        for j, f in enumerate(ds["smooth"]):
            res[f"ps_{f}"].append(partial_effect(m, j, G[f][1]))
        if b % 10 == 0:
            print(name, "replicate", b, flush=True)
    np.savez(OUT / f"curves_{name}.npz", **{k: np.array(v) for k, v in res.items()},
             **{f"x_{f}": G[f][0] for f in ds["smooth"]}, **{f"obs_{f}": tr[f].values for f in ds["smooth"]})


def summarise():
    rows = []
    for name in FINAL:
        if not (OUT / f"curves_{name}.npz").exists():
            continue
        A = np.load(OUT / f"curves_{name}.npz")
        for mk, ml in [("vq", "sVQ-GAM"), ("ps", "P-spline GAM")]:
            def ci(v):
                v = np.asarray(v)
                return np.median(v), np.percentile(v, 2.5), np.percentile(v, 97.5)
            if name in ("low", "mid", "high"):
                x, F = A["x_TM"], A[f"{mk}_TM"]
                p01, p99 = np.quantile(A["obs_TM"], [0.01, 0.99])
                heat = [np.exp(np.interp(p99, x, f) - f.min()) for f in F]
                mmt = [x[np.argmin(f)] for f in F]
                x2, F2 = A["x_TM_l13"], A[f"{mk}_TM_l13"]
                q01 = np.quantile(A["obs_TM_l13"], 0.01)
                cold = [np.exp(np.interp(q01, x2, f) - f.min()) for f in F2]
                xc, FC = A["x_covid_l1"], A[f"{mk}_covid_l1"]
                cov = [np.exp(np.interp(np.log1p(5.0), xc, f) - np.interp(0.0, xc, f)) for f in FC]
                xs, FS = A["x_season"], A[f"{mk}_season"]
                amp = [np.exp(f.max() - f.min()) for f in FS]
                xp, FP = A["x_pm2_5"], A[f"{mk}_pm2_5"]
                p10, p90 = np.quantile(A["obs_pm2_5"], [0.1, 0.9])
                pm = [np.exp(np.interp(p90, xp, f) - np.interp(p10, xp, f)) for f in FP]
                for lab, v in [("RR heat, P99 vs minimum (same week)", heat), ("MMT (°C)", mmt),
                               ("RR cold, P1 vs minimum (weeks t-1..t-3)", cold),
                               ("RR COVID-19, 5 vs 0 deaths/1e5", cov), ("Seasonal amplitude (max/min)", amp),
                               ("RR PM2.5, P90 vs P10", pm)]:
                    med, lo, hi = ci(v)
                    rows.append(dict(dataset=name, model=ml, quantity=lab, median=med, ci_lo=lo, ci_hi=hi, B=len(v)))
            else:
                x, F = A["x_t2m_mean"], A[f"{mk}_t2m_mean"]
                lo_, hi_ = max(0, x.min()), min(20, x.max())
                rr = [np.exp(np.interp(hi_, x, f) - np.interp(lo_, x, f)) for f in F]
                FS = A[f"{mk}_season"]
                amp = [np.exp(f.max() - f.min()) for f in FS]
                for lab, v in [(f"RR temperature, {hi_:.0f} vs {lo_:.0f} °C", rr), ("Seasonal amplitude (max/min)", amp)]:
                    med, lo, hi = ci(v)
                    rows.append(dict(dataset=name, model=ml, quantity=lab, median=med, ci_lo=lo, ci_hi=hi, B=len(v)))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "summaries.csv", index=False)
    print(T.round(3).to_string())


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "summary":
        summarise()
    else:
        for nm in args:
            run(nm)
        summarise()
