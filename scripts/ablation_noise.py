"""
Noise robustness and architectural ablations.

(i) robustness of fitted VQ-GAMs to finite sampling and gate noise,
(ii) architectural ablations (width N, re-uploading depth L, roughness penalty, readout,
COVID-19 covariate).  Reference settings: low-altitude cohort / test 2023 and
Slovenska Bistrica / test 2022.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.data import get_dataset
from src.models import AngleEncoder, QuantumBank, fit_additive, predict_additive
from src.analysis import load_vqgam, bank_expectations_noisy, bank_expectations_shots
from src.qsim import RT
from src.metrics import point_metrics

OUT = ROOT / "results/robustness"
OUT.mkdir(parents=True, exist_ok=True)
CASES = [("low", 2023), ("slovenska_bistrica", 2022)]


def prepare(name, year):
    ds = get_dataset(name, "conditional")
    tr, te = ds["split"](ds["df"], year)
    Dtr, Dte = ds["design"](tr), ds["design"](te)
    enc = AngleEncoder(ds["cyclic"]).fit(Dtr["Z"])
    return ds, Dtr, Dte, enc


def eta_from_F(m, Ftr, Fc, Lc, Oc, yc):
    """Fc, Lc, Oc, yc include one conditioning row before the test window (AR(1) term)."""
    c = Ftr.mean(0)
    s = Oc + m.b0.item() + Lc @ m.beta.detach().numpy() + (Fc - c).sum(1)
    phi = float(m.phi)
    return s[1:] + phi * (np.log(yc[:-1] + 0.5) - s[:-1])


def robustness():
    rows = []
    rng = np.random.default_rng(11)
    for name, year in CASES:
        ds, Dtr, Dte, enc = prepare(name, year)
        models, P = load_vqgam(name, year)
        Ztr, Zte = enc.transform(Dtr["Z"]), enc.transform(Dte["Z"])
        Ltr, Lte = Dtr["L"] - P["lmu"], Dte["L"] - P["lmu"]
        Zc, Lc = np.vstack([Ztr[-1:], Zte]), np.vstack([Ltr[-1:], Lte])
        Oc, yc = np.r_[Dtr["O"][-1:], Dte["O"]], np.r_[Dtr["y"][-1:], Dte["y"]]
        y = Dte["rate"]
        conv = (lambda mu: 1e5 * mu / Dte["pop"]) if ds["kind"] == "mort" else (lambda mu: mu)

        def score(F_tr_list, F_te_list, tag, val):
            mus = [np.exp(eta_from_F(m, Ftr.numpy(), Fte.numpy(), Lc, Oc, yc))
                   for m, Ftr, Fte in zip(models, F_tr_list, F_te_list)]
            pm = point_metrics(y, conv(np.mean(mus, 0)), mape=False)
            rows.append(dict(dataset=name, test_year=year, setting=tag, value=val, **pm))
            return pm
        exact_tr = [m.bank(torch.tensor(Ztr, dtype=RT)).detach() for m in models]
        exact_te = [m.bank(torch.tensor(Zc, dtype=RT)).detach() for m in models]
        print(name, "exact", score(exact_tr, exact_te, "exact", 0))
        for shots in [64, 256, 1024, 4096, 16384]:
            for rep in range(5):
                Ftr = [bank_expectations_shots(m.bank, Ztr, shots, rng) for m in models]
                Fte = [bank_expectations_shots(m.bank, Zc, shots, rng) for m in models]
                pm = score(Ftr, Fte, "shots", shots)
            print(name, "shots", shots, round(pm["MAE"], 3), flush=True)
        for p2 in [1e-3, 3e-3, 1e-2, 3e-2]:
            Ftr = [bank_expectations_noisy(m.bank, Ztr, p2 / 10, p2, 0.01) for m in models]
            Fte = [bank_expectations_noisy(m.bank, Zc, p2 / 10, p2, 0.01) for m in models]
            pm = score(Ftr, Fte, "depolarising (raw)", p2)
            # classical affine recalibration of each smoother output on the training window
            import statsmodels.api as sm
            mus = []
            for m, ftr, fte in zip(models, Ftr, Fte):
                ftr, fte = ftr.numpy(), fte.numpy()
                phi = float(m.phi)
                # recalibrate per-smoother scales on the training window, keeping the fitted AR(1) coefficient:
                # regress y_t on [f_jt - phi f_j,t-1] with offset o_t + phi (log(y_{t-1}+1/2) - o_{t-1})
                X = np.column_stack([ftr - ftr.mean(0), Ltr])
                Xd = X[1:] - phi * X[:-1]
                off = Dtr["O"][1:] + phi * (np.log(Dtr["y"][:-1] + 0.5) - Dtr["O"][:-1])
                A = sm.add_constant(Xd, has_constant="add") * np.r_[1 - phi, np.ones(Xd.shape[1])]
                keep = np.r_[True, Xd.std(0) > 0]
                r = sm.GLM(Dtr["y"][1:], A[:, keep], family=sm.families.NegativeBinomial(alpha=float(torch.exp(m.log_alpha))),
                           offset=off).fit()
                Xc = np.column_stack([fte - ftr.mean(0), Lc])
                Xcd = Xc[1:] - phi * Xc[:-1]
                Bm = (sm.add_constant(Xcd, has_constant="add") * np.r_[1 - phi, np.ones(Xcd.shape[1])])[:, keep]
                offc = Oc[1:] + phi * (np.log(yc[:-1] + 0.5) - Oc[:-1])
                mus.append(np.exp(Bm @ r.params + offc))
            pm2 = point_metrics(y, conv(np.mean(mus, 0)), mape=False)
            rows.append(dict(dataset=name, test_year=year, setting="depolarising (recalibrated)", value=p2, **pm2))
            print(name, "noise", p2, round(pm["MAE"], 3), "recal", round(pm2["MAE"], 3), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "noise_shots.csv", index=False)


def ablations():
    rows = []
    variants = [("N1 L1", dict(N=1, L=1)), ("N1 L3", dict(N=1, L=3)), ("N2 L2", dict(N=2, L=2)),
                ("N3 L1", dict(N=3, L=1)), ("N3 L2 (default)", dict(N=3, L=2)), ("N3 L3", dict(N=3, L=3)),
                ("N4 L2", dict(N=4, L=2)), ("no roughness penalty", dict(N=3, L=2, lam=0.0)),
                ("penalty x 0.1", dict(N=3, L=2, lam_mult=0.1)), ("penalty x 10", dict(N=3, L=2, lam_mult=10.0)),
                ("single-qubit readout", dict(N=3, L=2, readout="single")),
                ("linear entangler", dict(N=3, L=2, ent="linear")),
                ("without COVID-19 covariate", dict(N=3, L=2, drop="covid_l1"))]
    for name, year in CASES:
        ds, Dtr, Dte, enc = prepare(name, year)
        _, P = load_vqgam(name, year)
        for vname, v in variants:
            if v.get("drop") and v["drop"] not in ds["smooth"]:
                continue
            keep = [j for j, s in enumerate(ds["smooth"]) if s != v.get("drop")]
            cyc = [ds["cyclic"][j] for j in keep]
            e2 = AngleEncoder(cyc).fit(Dtr["Z"][:, keep])
            Ztr, Zte = e2.transform(Dtr["Z"][:, keep]), e2.transform(Dte["Z"][:, keep])
            doms = [e2.domain(j) for j in range(len(keep))]
            lmu = Dtr["L"].mean(0)
            lam = v.get("lam", P["lam"] * v.get("lam_mult", 1.0))
            MU = []
            for sd in [0, 1, 2]:
                bank = QuantumBank(len(keep), v["N"], v["L"], ent=v.get("ent", "ring"),
                                   readout="weighted" if v.get("readout") != "single" else "single", seed=sd)
                m, h = fit_additive(bank, Ztr, Dtr["L"] - lmu, Dtr["O"], Dtr["y"], doms, lam, epochs=900)
                mu, a = predict_additive(m, np.vstack([Ztr[-1:], Zte]), np.vstack([(Dtr["L"] - lmu)[-1:], Dte["L"] - lmu]),
                                         np.r_[Dtr["O"][-1:], Dte["O"]], np.r_[Dtr["y"][-1:], Dte["y"]])
                MU.append(mu)
            conv = 1e5 / Dte["pop"] if ds["kind"] == "mort" else 1.0
            pm = point_metrics(Dte["rate"], np.mean(MU, 0) * conv, mape=False)
            rows.append(dict(dataset=name, test_year=year, variant=vname, n_params=bank.n_params(),
                             K=v["N"] * v["L"], lam=lam, train_nll=h["nll"][-1], **pm))
            print(name, vname, round(pm["MAE"], 3), round(pm["R2"], 3), flush=True)
            pd.DataFrame(rows).to_csv(OUT / "ablations.csv", index=False)


if __name__ == "__main__":
    which = sys.argv[1:] or ["robust", "ablate"]
    if "robust" in which:
        robustness()
    if "ablate" in which:
        ablations()
