"""
Sensitivity of the Lyme borreliosis temperature and seasonal effects
to the roughness penalty, to the seasonal term and to the covariate set.

For each region (final training window: Slovenska Bistrica <=2021, Podravje <=2019; conditional
protocol unless stated) the VQ-GAM is refitted (three initializations) under each specification;
we report the temperature rate ratio between 0 and 20 deg C (or the observed range if narrower), the
seasonal amplitude, the training deviance and the one-step test MAE of the following year.
"""
import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.data import get_dataset, LYME_LIN
from src.models import AngleEncoder, QuantumBank, PSplineBank, fit_additive, predict_additive, DELTA
from src.analysis import partial_effect

FINAL = {"slovenska_bistrica": 2022, "podravje": 2020}
OUT = ROOT / "results/lyme_sensitivity"
OUT.mkdir(parents=True, exist_ok=True)

VARIANTS = [
    ("Default (season + T + P)", dict(cols=["season", "t2m_mean", "precip_total"])),
    ("Penalty x 0.1", dict(cols=["season", "t2m_mean", "precip_total"], lam_mult=0.1)),
    ("Penalty x 10", dict(cols=["season", "t2m_mean", "precip_total"], lam_mult=10)),
    ("No seasonal term", dict(cols=["t2m_mean", "precip_total"])),
    ("No temperature term", dict(cols=["season", "precip_total"])),
    ("No precipitation term", dict(cols=["season", "t2m_mean"])),
    ("Temperature of month m-1", dict(cols=["season", "t2m_l1", "precip_total"])),
    ("Single-harmonic smoothers (N=1, L=1)", dict(cols=["season", "t2m_mean", "precip_total"], N=1, L=1)),
    ("P-spline twin (default terms)", dict(cols=["season", "t2m_mean", "precip_total"], pspline=True)),
]


def run():
    rows = []
    for region, year in FINAL.items():
        ds = get_dataset(region, "conditional")
        tr, te = ds["split"](ds["df"], year)
        lam0 = pickle.load(open(ROOT / f"results/models/conditional/vqgam_{region}_{year}.pkl", "rb"))["lam"]
        for vname, v in VARIANTS:
            cols = v["cols"]
            cyc = [c == "season" for c in cols]
            enc = AngleEncoder(cyc).fit(tr[cols].values)
            Ztr, Zte = enc.transform(tr[cols].values), enc.transform(te[cols].values)
            doms = [enc.domain(j) for j in range(len(cols))]
            Ltr = tr[LYME_LIN].values - tr[LYME_LIN].values.mean(0); Lte = te[LYME_LIN].values - tr[LYME_LIN].values.mean(0)
            ytr, yte = tr.cases.values.astype(float), te.cases.values.astype(float)
            Otr, Ote = np.zeros(len(tr)), np.zeros(len(te))
            lam = lam0 * v.get("lam_mult", 1.0)
            RR, AMP, MAE, NLL = [], [], [], []
            for sd in ([0] if v.get("pspline") else [0, 1, 2]):
                bank = PSplineBank(len(cols), doms, cyc) if v.get("pspline") else QuantumBank(len(cols), v.get("N", 3), v.get("L", 2), seed=sd)
                m, h = fit_additive(bank, Ztr, Ltr, Otr, ytr, doms, lam, epochs=700)
                mu, _ = predict_additive(m, np.vstack([Ztr[-1:], Zte]), np.vstack([Ltr[-1:], Lte]), np.r_[Otr[-1:], Ote],
                                         np.r_[ytr[-1:], yte])
                MAE.append(np.mean(np.abs(mu - yte))); NLL.append(h["nll"][-1])
                tcol = [c for c in cols if c.startswith("t2m")]
                if tcol:
                    j = cols.index(tcol[0])
                    x = tr[tcol[0]].values
                    a, b = max(0.0, x.min()), min(20.0, x.max())
                    g = DELTA + (np.pi - 2 * DELTA) * (np.array([a, b]) - enc.lo[j]) / (enc.hi[j] - enc.lo[j])
                    f = partial_effect(m, j, g)
                    RR.append(np.exp(f[1] - f[0]))
                if "season" in cols:
                    j = cols.index("season")
                    f = partial_effect(m, j, np.linspace(0, 2 * np.pi, 121))
                    AMP.append(np.exp(f.max() - f.min()))
            rows.append(dict(region=region, variant=vname, lam=lam, RR_temp_0_20=np.mean(RR) if RR else np.nan,
                             RR_temp_sd=np.std(RR) if RR else np.nan, seasonal_amplitude=np.mean(AMP) if AMP else np.nan,
                             train_nll=np.mean(NLL), test_MAE=np.mean(MAE), test_year=year))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "lyme_sensitivity.csv", index=False)


if __name__ == "__main__":
    run()
