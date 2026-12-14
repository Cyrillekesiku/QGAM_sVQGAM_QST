"""The one external block in which the sVQ-GAM and its Fourier twin differed (London, 2003,
operational protocol; forward validation selected lambda = 1e-7 for the circuits and 0.1 for the Fourier-GAM).
Each sVQ-GAM ensemble member is compared with a Fourier-GAM fitted with the same lambda from the same seed and stopped
at the training objective reached by that member (as in analysis F of quantum_specificity.py), and with a fully
trained Fourier-GAM at the same lambda. Output: results/external/specificity/london2003_check.csv"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
torch.set_num_threads(1)
from src.models import FourierBank, fit_additive, predict_additive  # noqa: E402
from src.analysis import load_vqgam  # noqa: E402
import importlib  # noqa: E402
spec = importlib.import_module("quantum_specificity")
rng = np.random.default_rng(7)
b = spec.block("ew_london", "operational", 2003)
qm, P = load_vqgam("ew_london", 2003, "operational")
lam = P["lam"]
heat = np.isin(np.array(b["dates"]), ["2003-08-04", "2003-08-11"])
rows = []
for k, m in enumerate(qm):
    target = P["nll"][k][-1]
    mu, a = predict_additive(m, b["Zc"], b["Lc"], b["Oc"], b["yc"])
    cq = spec.crps_of(b, mu, a, rng)
    fe, h = fit_additive(FourierBank(b["Ztr"].shape[1], 6, seed=k), b["Ztr"], b["Ltr"], b["Otr"], b["ytr"], b["doms"],
                         lam, epochs=700, stop_nll=target)
    mu, a = predict_additive(fe, b["Zc"], b["Lc"], b["Oc"], b["yc"]); ce = spec.crps_of(b, mu, a, rng)
    ff, h2 = fit_additive(FourierBank(b["Ztr"].shape[1], 6, seed=k), b["Ztr"], b["Ltr"], b["Otr"], b["ytr"], b["doms"],
                          lam, epochs=700)
    mu, a = predict_additive(ff, b["Zc"], b["Lc"], b["Oc"], b["yc"]); cf = spec.crps_of(b, mu, a, rng)
    rows.append(dict(member=k, lam=lam, nll_svq=target, nll_fourier_es=h["nll"][-1], nll_fourier_full=h2["nll"][-1],
                     epochs_es=len(h["nll"]), crps_svq=cq.mean(), crps_fourier_es=ce.mean(), crps_fourier_full=cf.mean(),
                     heat_svq=cq[heat].mean(), heat_fourier_es=ce[heat].mean(), heat_fourier_full=cf[heat].mean()))
    print(rows[-1], flush=True)
T = pd.DataFrame(rows)
T.to_csv(ROOT / "results/external/specificity/london2003_check.csv", index=False)
print(T.mean(numeric_only=True).round(3).to_string())
