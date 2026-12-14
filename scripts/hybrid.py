"""
Hybrid quantum-classical forecasts built on the fitted sVQ-GAM.

For every block of the benchmark (France/Slovenia and external validation, both protocols), the five fitted sVQ-GAMs
of the benchmark (results/models) are evaluated exactly on the training window and the test year, and two hybrids are
formed with gradient-boosted trees (LightGBM, the hyperparameters and features of the benchmark comparator):

  residual correction  LightGBM learns the one-step log-scale working residual log(y_t + 1/2) - log mu_t of the
                       sVQ-GAM on the training window; the forecast mean becomes mu_t exp(r_t), with the NB
                       predictive distribution of the sVQ-GAM (mixture over the five initializations).
  stacking             the log of the one-step sVQ-GAM forecast is added as a feature of the LightGBM comparator
                       (transformed outcome, Gaussian predictive distribution, as in the benchmark).

Scores are compared with the sVQ-GAM and LightGBM of the benchmark on identical forecasts.
Usage: python scripts/hybrid.py run [fr|ext]   then   python scripts/hybrid.py summary
Outputs: results/hybrid/predictions_<group>.csv, results/hybrid/summary.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.data import EXTERNAL, get_dataset
from src.analysis import load_vqgam
from src.models import predict_additive
from src import baselines as Bl
from src.metrics import nb_samples
from src.sensitivity import Block, score_draws, residual_diagnostics, block_bootstrap_ratio

OUT = ROOT / "results/hybrid"
OUT.mkdir(parents=True, exist_ok=True)
FR = ["low", "mid", "high", "slovenska_bistrica", "podravje"]
N_DRAWS = 4000


def run(group):
    dsets = FR if group == "fr" else EXTERNAL
    base = ROOT / ("results" if group == "fr" else "results/external")
    preds = []
    for protocol in ["operational", "conditional"]:
        for name in dsets:
            for year in get_dataset(name, protocol)["years"]:
                B = Block(name, year, protocol)
                models, P = load_vqgam_any(base, name, year, protocol)
                # in-sample one-step means (rows 1..M-1) and test forecasts, every initialization
                MUtr, MUte, AL = [], [], []
                Zc = np.vstack([B.Ztr[-1:], B.Zte]); Lc = np.vstack([B.Ltr[-1:], B.Lte])
                Oc = np.r_[B.Dtr["O"][-1:], B.Dte["O"]]; yc = np.r_[B.Dtr["y"][-1:], B.Dte["y"]]
                for m in models:
                    a, al = predict_additive(m, B.Ztr, B.Ltr, B.Dtr["O"], B.Dtr["y"])
                    b, _ = predict_additive(m, Zc, Lc, Oc, yc)
                    MUtr.append(a); MUte.append(b); AL.append(al)
                MUtr, MUte, AL = np.array(MUtr), np.array(MUte), np.array(AL)
                mtr, mte = MUtr.mean(0), MUte.mean(0)
                # features of the benchmark ML comparators (lagged outcome, no trend)
                Zb_tr = np.column_stack([B.Dtr["Z"], B.Dtr["lag"]]); Zb_te = np.column_stack([B.Dte["Z"], B.Dte["lag"]])
                cyc = list(B.ds["cyclic"]) + [False]
                e0, e1 = np.zeros((len(Zb_tr), 0)), np.zeros((len(Zb_te), 0))
                Gtr = Bl.flat_features(Zb_tr, e0, cyc)[1:]
                Gte = Bl.flat_features(Zb_te, e1, cyc)
                ytr = B.Dtr["y"][1:]
                rng = np.random.default_rng([35, year, len(name), protocol == "operational"])
                # (1) residual correction
                r = np.log(ytr + 0.5) - np.log(mtr)
                rhat, _ = Bl.lgbm(Gtr, r, Gte)
                S = B.to_outcome(nb_samples(MUte * np.exp(rhat)[None], AL, n=N_DRAWS, rng=rng))
                sc = score_draws(B.y_te, S, rng, B.kind == "mort")
                preds.append(frame(B, "Residual correction", sc))
                # (2) stacking: sVQ-GAM one-step forecast as a feature of the LightGBM comparator
                tf = np.log if B.kind == "mort" else np.log1p
                rate_fit = (1e5 * mtr / B.Dtr["pop"][1:]) if B.kind == "mort" else mtr
                rate_fc = (1e5 * mte / B.pop_te) if B.kind == "mort" else mte
                m_, s_ = Bl.lgbm(np.column_stack([Gtr, tf(rate_fit)]), tf(B.Dtr["rate"][1:]),
                                 np.column_stack([Gte, tf(rate_fc)]))
                t = m_[:, None] + s_[:, None] * rng.standard_normal((len(m_), N_DRAWS))
                S = np.exp(t) if B.kind == "mort" else np.clip(np.expm1(t), 0, None)
                sc = score_draws(B.y_te, S, rng, B.kind == "mort")
                preds.append(frame(B, "Stacking", sc))
                print(group, protocol, name, year, "done", flush=True)
    pd.concat(preds).to_csv(OUT / f"predictions_{group}.csv", index=False)


def frame(B, label, sc):
    return pd.DataFrame(dict(protocol=B.protocol, dataset=B.name, test_year=B.year, model=label,
                             date=pd.to_datetime(B.Dte["date"]).strftime("%Y-%m-%d"), y=B.y_te, **sc))


def load_vqgam_any(base, name, year, protocol):
    import pickle
    from src.models import QuantumBank, AdditiveNB
    P = pickle.load(open(base / f"models/{protocol}/vqgam_{name}_{year}.pkl", "rb"))
    ms = []
    for st in P["states"]:
        m = AdditiveNB(QuantumBank(P["p"], P["N"], P["L"]), len(P["lmu"]), P["doms"])
        m.load_state_dict(st); ms.append(m)
    return ms, P


def summary():
    rows = []
    rng = np.random.default_rng(351)
    for group, base, dsets in [("fr", ROOT / "results", FR), ("ext", ROOT / "results/external", EXTERNAL)]:
        f = OUT / f"predictions_{group}.csv"
        if not f.exists():
            continue
        H = pd.read_csv(f)
        for protocol in ["operational", "conditional"]:
            for d in dsets:
                Pb = pd.read_csv(base / f"benchmark/{protocol}/predictions_{d}.csv")
                ref = Pb[Pb.model == "sVQ-GAM"].sort_values("date").reset_index(drop=True)
                lg = Pb[Pb.model == "LightGBM"].sort_values("date").reset_index(drop=True)
                blk = 3 if d in ("slovenska_bistrica", "podravje") else 8
                for lab in ["Residual correction", "Stacking"]:
                    o = H[(H.protocol == protocol) & (H.dataset == d) & (H.model == lab)].sort_values("date") \
                        .reset_index(drop=True)
                    assert (o.date.values == ref.date.values).all()
                    e1, c1, _ = block_bootstrap_ratio(o.crps.values, ref.crps.values, blk, rng)
                    e2, c2, _ = block_bootstrap_ratio(o.crps.values, lg.crps.values, blk, rng)
                    rows.append(dict(group=group, protocol=protocol, dataset=d, model=lab, CRPS=o.crps.mean(),
                                     CRPS_svq=ref.crps.mean(), CRPS_lgbm=lg.crps.mean(),
                                     rel_vs_svq=e1, vs_svq_lo=c1[0], vs_svq_hi=c1[1],
                                     rel_vs_lgbm=e2, vs_lgbm_lo=c2[0], vs_lgbm_hi=c2[1],
                                     Cov95=np.mean((o.y >= o.lo95) & (o.y <= o.hi95)),
                                     **residual_diagnostics(o.pit.values, blk == 8)))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "summary.csv", index=False)
    print(T.round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        summary()
