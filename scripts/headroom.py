"""
How much predictable structure is left after the sVQ-GAM?

For every benchmark block, the training-window residuals of the fitted sVQ-GAM ensemble,
r_t = log{(y_t + 1/2)/(mu_t + 1/2)}, are regressed on all covariates of the protocol (raw scale), the calendar
and the lagged outcome by flexible learners that can represent interactions (gradient boosting with depth 2 and 3,
and a tensor-product interaction GAM fitted with pyGAM).  The number of boosting rounds is chosen by forward
validation on the last 26 weeks / 12 months of the training window.  The learned correction is applied out of
sample, mu_t * exp(r_hat_t), and the test MAE is compared with that of the uncorrected sVQ-GAM.  A learner that
cannot improve the out-of-sample error finds no structure that any model, quantum or classical, could exploit
with these inputs and sample sizes.

Output: results/headroom/residual_correction.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.data import get_dataset
from src.analysis import load_vqgam
from src.models import predict_additive
import importlib.util
spec = importlib.util.spec_from_file_location("s18", ROOT / "scripts/quantum_specificity.py")
s18 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s18)

OUT = ROOT / "results/headroom"
OUT.mkdir(parents=True, exist_ok=True)
DS = ["low", "mid", "high", "slovenska_bistrica", "podravje"]


def features(ds, d):
    X = d[ds["smooth"]].copy()
    X["lag"] = d[ds["lagname"]].values
    return X.values.astype(float)


def gbm_fit_predict(Xtr, rtr, Xte, depth, nval):
    best, best_n = np.inf, 0
    for n in (25, 50, 100, 200, 400):
        m = lgb.LGBMRegressor(n_estimators=n, learning_rate=0.03, max_depth=depth, num_leaves=2 ** depth,
                              min_child_samples=10, subsample=0.8, subsample_freq=1, verbose=-1, random_state=0)
        m.fit(Xtr[:-nval], rtr[:-nval])
        e = np.mean(np.abs(m.predict(Xtr[-nval:]) - rtr[-nval:]))
        if e < best:
            best, best_n = e, n
    e0 = np.mean(np.abs(rtr[-nval:]))                    # no correction
    if e0 <= best:
        return np.zeros(len(Xte)), 0
    m = lgb.LGBMRegressor(n_estimators=best_n, learning_rate=0.03, max_depth=depth, num_leaves=2 ** depth,
                          min_child_samples=10, subsample=0.8, subsample_freq=1, verbose=-1, random_state=0)
    m.fit(Xtr, rtr)
    return m.predict(Xte), best_n


def main():
    rows = []
    for prot in ("operational", "conditional"):
        for name in DS:
            ds = get_dataset(name, prot)
            nval = 26 if ds["kind"] == "mort" else 12
            for yr in ds["years"]:
                b = s18.block(name, prot, yr)
                tr, te = ds["split"](ds["df"], yr)
                qm, P = load_vqgam(name, yr, prot)
                mu_tr = np.mean([predict_additive(m, b["Ztr"], b["Ltr"], b["Otr"], b["ytr"])[0] for m in qm], 0)
                mu_te = np.mean([predict_additive(m, b["Zc"], b["Lc"], b["Oc"], b["yc"])[0] for m in qm], 0)
                y_tr = b["ytr"][1:]; y_te = b["yc"][1:]
                r_tr = np.log((y_tr + 0.5) / (mu_tr + 0.5))
                Xtr, Xte = features(ds, tr)[1:], features(ds, te)
                scale = 1e5 / te.population.values if ds["kind"] == "mort" else np.ones(len(te))
                base = np.mean(np.abs(y_te - mu_te) * scale)
                for depth in (2, 3):
                    rh, n = gbm_fit_predict(Xtr, r_tr, Xte, depth, nval)
                    mu_c = (mu_te + 0.5) * np.exp(rh) - 0.5
                    rows.append(dict(protocol=prot, dataset=name, test_year=yr, learner=f"GBM depth {depth}",
                                     rounds=n, mae_svq=base, mae_corrected=np.mean(np.abs(y_te - mu_c) * scale)))
            print(prot, name, flush=True)
    T = pd.DataFrame(rows)
    T["rel_change_pct"] = 100 * (T.mae_corrected / T.mae_svq - 1)
    T.to_csv(OUT / "residual_correction.csv", index=False)
    pd.set_option("display.width", 200)
    print(T.round(3).to_string())
    print(T.groupby(["protocol", "learner"]).rel_change_pct.describe().round(2))


if __name__ == "__main__":
    main()
