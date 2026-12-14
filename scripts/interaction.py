"""
Season x temperature interaction smoothers: quantum (sVQ-GAM-2D) against its classical twins.

The two main-effect smoothers of season and temperature are replaced by one bivariate smoother f(season, T);
the other covariates keep univariate smoothers of the same family.  Everything else (likelihood, offset,
AR(1) term, centring, exact roughness penalty, adaptive forward-validation grid for lambda, optimizer, epochs,
rolling origin, predictive draws) is identical to benchmark.py.

Families
  sVQ-GAM-2D                quantum bivariate circuit (N=3, L=2 uploads of each variable; 48 parameters)
  Fourier-GAM-2D            full tensor-product Fourier smoother (13 x 13 = 169 coefficients), same penalty
  Low-rank Fourier-GAM-2D   rank-2 tensor Fourier smoother (52 parameters, matched to the circuit), same penalty

Usage: python scripts/interaction.py <protocol> <datasets...>
Outputs: results/interaction/<protocol>/{metrics,predictions}_<dataset>.csv
"""
import sys, time, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.data import get_dataset
from src.models import AngleEncoder
from src.interact import InteractionBank
from src.metrics import point_metrics, crps_samples, interval_metrics, nb_samples

spec = importlib.util.spec_from_file_location("bench", ROOT / "scripts/benchmark.py")
bench = importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)

FAMILIES = [("sVQ-GAM-2D", "quantum", [0, 1, 2, 3, 4]),
            ("Fourier-GAM-2D", "tensor", [0]),
            ("Low-rank Fourier-GAM-2D", "lowrank", [0, 1, 2, 3, 4])]


def run(protocol, name):
    out = ROOT / f"results/interaction/{protocol}"; out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2024)
    ds = get_dataset(name, protocol)
    kind = ds["kind"]; nval = 26 if kind == "mort" else 12
    rows, preds = [], []
    for year in ds["years"]:
        tr, te = ds["split"](ds["df"], year)
        Dtr, Dte = ds["design"](tr), ds["design"](te)
        enc = AngleEncoder(ds["cyclic"]).fit(Dtr["Z"])
        Ztr, Zte = enc.transform(Dtr["Z"]), enc.transform(Dte["Z"])
        doms = [enc.domain(j) for j in range(Ztr.shape[1])]
        lmu = Dtr["L"].mean(0); Ltr, Lte = Dtr["L"] - lmu, Dte["L"] - lmu
        y_te, pop_te = Dte["rate"], Dte["pop"]
        scale = np.mean(np.abs(np.diff(Dtr["rate"])))
        for label, fam, seeds in FAMILIES:
            t1 = time.time()
            fn = lambda s, fam=fam: InteractionBank(fam, Ztr.shape[1], doms, seed=s)
            ms, MU, AL, lam, sc, hists = bench.additive_family(fn, Ztr, Ltr, Dtr["O"], Dtr["y"], Zte, Lte, Dte["O"],
                                                               Dte["y"], doms, nval, seeds)
            S = nb_samples(MU, AL, n=bench.N_DRAWS, rng=rng)
            S = 1e5 * S / pop_te[:, None] if kind == "mort" else S
            mean = S.mean(1); lo, hi = np.quantile(S, [0.025, 0.975], 1); q25, q75 = np.quantile(S, [0.25, 0.75], 1)
            crps = crps_samples(y_te, S)
            m = point_metrics(y_te, mean, scale=scale, mape=(kind == "mort")); m.update(interval_metrics(y_te, lo, hi))
            m.update(CRPS=crps.mean(), model=label, dataset=name, test_year=year, protocol=protocol, lam=lam,
                     n_params=ms[0].bank.n_params(), train_seconds=time.time() - t1,
                     train_nll=float(np.mean([h["nll"][-1] for h in hists])))
            rows.append(m)
            preds.append(pd.DataFrame(dict(protocol=protocol, dataset=name, test_year=year, model=label,
                                           date=pd.to_datetime(Dte["date"]).strftime("%Y-%m-%d"), y=y_te, mean=mean,
                                           lo95=lo, hi95=hi, crps=crps, pit=bench.pit_randomized(y_te, S, rng))))
            with open(ROOT / f"results/interaction/{protocol}/{fam}_{name}_{year}.pkl", "wb") as f:
                pickle.dump(dict(states=[mm.state_dict() for mm in ms], enc=enc, lmu=lmu, lam=lam, lam_scores=sc,
                                 doms=doms, nll=[h["nll"] for h in hists]), f)
            print(f"  [{protocol} {name} {year}] {label:26s} CRPS={crps.mean():.3f} MAE={m['MAE']:.3f} "
                  f"lam={lam:g} t={time.time() - t1:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(out / f"metrics_{name}.csv", index=False)
        pd.concat(preds).to_csv(out / f"predictions_{name}.csv", index=False)


if __name__ == "__main__":
    for nm in sys.argv[2:]:
        run(sys.argv[1], nm)
