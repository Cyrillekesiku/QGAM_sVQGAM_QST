"""
Rolling-origin, one-step-ahead forecasting benchmark.

For every dataset (3 French altitude strata, 2 Slovenian regions), every test year (expanding
training window that ends the previous December) and every forecasting protocol
(operational / conditional, see src/data.py), all models are fitted on identical inputs and
evaluated on identical held-out weeks/months.  For each forecast we store the predictive mean,
the 50% and 95% central intervals, the CRPS and the randomized PIT value, so that every score
and test can be recomputed per observation.

Usage: python scripts/benchmark.py <protocol> <dataset> [<dataset> ...]
"""
import os, sys, time, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)

from src.data import get_dataset
from src.models import (AngleEncoder, QuantumBank, FourierBank, PSplineBank, fit_additive, predict_additive,
                        OriginalVQGAM as NaiveVQGAM)
from src import baselines as B
from src.metrics import point_metrics, crps_samples, interval_metrics, nb_samples

LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]   # initial grid, extended adaptively (see additive_family)
LAM_MIN, LAM_MAX = 1e-6, 1e6
SEEDS = [0, 1, 2, 3, 4]
N_Q, L_Q = 3, 2
EPOCHS, LAM_EPOCHS = 700, 400
N_DRAWS = 4000
QUICK = bool(os.environ.get("QGAM_QUICK"))       # smoke test (pipeline.py smoke): reduced settings, separate folder
if QUICK:
    LAMBDAS, SEEDS, EPOCHS, LAM_EPOCHS, N_DRAWS = [0.1, 1.0, 10.0], [0, 1], 60, 40, 500
    LAM_MIN, LAM_MAX = 1e-2, 1e2


def gaussian_to_outcome(m, sd, kind, rng):
    """Predictive N(m, sd) on the transformed scale -> draws on the outcome scale."""
    t = m[:, None] + sd[:, None] * rng.standard_normal((len(m), N_DRAWS))
    return np.exp(t) if kind == "mort" else np.clip(np.expm1(t), 0, None)


def pit_randomized(y, S, rng):
    lo = (S < y[:, None]).mean(1)
    eq = (S == y[:, None]).mean(1)
    return lo + rng.uniform(size=len(y)) * eq


def additive_family(bank_fn, Ztr, Ltr, Otr, ytr, Zte, Lte, Ote, yte, doms, nval, seeds, fixed_lam=None):
    """lambda by forward (one-step) validation on the last `nval` training periods, then a seed
    ensemble refitted on the whole training block; one-step-ahead forecasts on the test block.
    The AR(1) term is conditioned on the last training observation for the first test period
    and on observed outcomes thereafter (no recursion is needed at horizon 1)."""
    scores = {}

    def score(lam):
        m, _ = fit_additive(bank_fn(seeds[0]), Ztr[:-nval], Ltr[:-nval], Otr[:-nval], ytr[:-nval], doms, lam,
                            epochs=LAM_EPOCHS)
        k = slice(len(ytr) - nval - 1, len(ytr))
        mu, a = predict_additive(m, Ztr[k], Ltr[k], Otr[k], ytr[k])
        with torch.no_grad():
            scores[lam] = float(m.nb_nll(torch.tensor(ytr[-nval:]), torch.log(torch.tensor(mu)), m.log_alpha).mean())

    for lam in (LAMBDAS if fixed_lam is None else []):
        score(lam)
    # adaptive extension: while the minimum lies at an edge of the grid, add the next decade beyond it
    while fixed_lam is None:
        lam = min(scores, key=scores.get)
        lo, hi = min(scores), max(scores)
        # bounds compared on the log scale: repeated division by 10 is not exact in floating point
        if lam == hi and np.log10(hi) < np.log10(LAM_MAX) - 1e-6:
            score(float(f"{hi * 10:.0e}"))
        elif lam == lo and np.log10(lo) > np.log10(LAM_MIN) + 1e-6:
            score(float(f"{lo / 10:.0e}"))
        else:
            break
    if fixed_lam is not None:
        lam = fixed_lam
    Zc, Lc, Oc, yc = (np.vstack([Ztr[-1:], Zte]), np.vstack([Ltr[-1:], Lte]), np.r_[Otr[-1:], Ote], np.r_[ytr[-1:], yte])
    models, MU, AL, hists = [], [], [], []
    for sd in seeds:
        m, h = fit_additive(bank_fn(sd), Ztr, Ltr, Otr, ytr, doms, lam, epochs=EPOCHS)
        mu, a = predict_additive(m, Zc, Lc, Oc, yc)
        models.append(m); MU.append(mu); AL.append(a); hists.append(h)
    return models, np.array(MU), np.array(AL), lam, scores, hists


def _write_merged(out, name, M, P):
    """Write the result files of a dataset, keeping the rows of test years that this run did not refit
    (so that a benchmark can be run, or resumed, one test year at a time)."""
    fm, fp = out / f"metrics_{name}.csv", out / f"predictions_{name}.csv"
    if fm.exists() and fp.exists():
        M0, P0 = pd.read_csv(fm), pd.read_csv(fp)
        M = pd.concat([M0[~M0.test_year.isin(M.test_year.unique())], M]).sort_values("test_year", kind="stable")
        P = pd.concat([P0[~P0.test_year.isin(P.test_year.unique())], P]).sort_values(["test_year", "date"], kind="stable")
    M.to_csv(fm, index=False)
    P.to_csv(fp, index=False)


def run(protocol, name, years=None, additive_only=False, families=None, skip=()):
    ds = get_dataset(name, protocol)
    base = ROOT / ("results/external" if ds.get("external") else "results")
    if QUICK:
        base = ROOT / "results/_smoke"
    out = base / f"benchmark/{protocol}"
    mdir = base / f"models/{protocol}"
    out.mkdir(parents=True, exist_ok=True); mdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2024)
    kind, df = ds["kind"], ds["df"]
    nval = 26 if kind == "mort" else 12
    rows, preds = [], []
    for year in [y for y in ds["years"] if years is None or y in years]:
        t0 = time.time()
        if additive_only or ds.get("external"):
            rng = np.random.default_rng([2024, year])     # per-block stream: blocks can be run in any order
        tr, te = ds["split"](df, year)
        Dtr, Dte = ds["design"](tr), ds["design"](te)
        enc = AngleEncoder(ds["cyclic"]).fit(Dtr["Z"])
        Ztr, Zte = enc.transform(Dtr["Z"]), enc.transform(Dte["Z"])
        doms = [enc.domain(j) for j in range(Ztr.shape[1])]
        lmu = Dtr["L"].mean(0)
        Ltr, Lte = Dtr["L"] - lmu, Dte["L"] - lmu
        y_tr, y_te, pop_te = Dtr["rate"], Dte["rate"], Dte["pop"]
        scale = np.mean(np.abs(np.diff(y_tr)))           # MASE denominator: in-sample persistence MAE

        def add(mname, S, secs, extra=None):
            mean = S.mean(1)
            lo, hi = np.quantile(S, [0.025, 0.975], axis=1)
            q25, q75 = np.quantile(S, [0.25, 0.75], axis=1)
            crps = crps_samples(y_te, S)
            m = point_metrics(y_te, mean, scale=scale, mape=(kind == "mort"))
            m.update(interval_metrics(y_te, lo, hi))
            m.update(CRPS=crps.mean(), Cov50=np.mean((y_te >= q25) & (y_te <= q75)), train_seconds=secs, model=mname,
                     dataset=name, test_year=year, protocol=protocol, n_train=len(tr), n_test=len(te))
            if extra:
                m.update(extra)
            rows.append(m)
            preds.append(pd.DataFrame(dict(protocol=protocol, dataset=name, test_year=year, model=mname,
                                           date=pd.to_datetime(Dte["date"]).strftime("%Y-%m-%d"), y=y_te, mean=mean,
                                           lo95=lo, hi95=hi, lo50=q25, hi50=q75, crps=crps,
                                           pit=pit_randomized(y_te, S, rng))))
            print(f"  [{protocol} {name} {year}] {mname:24s} MAE={m['MAE']:.3f} RMSE={m['RMSE']:.3f} R2={m['R2']:.3f} "
                  f"CRPS={m['CRPS']:.3f} cov95={m['Cov95']:.2f} t={secs:.0f}s", flush=True)

        def nb_draws(MU, AL):
            S = nb_samples(MU, AL, n=N_DRAWS, rng=rng)
            return 1e5 * S / pop_te[:, None] if kind == "mort" else S

        # ------------------------------------------------ additive NB family (VQ-GAM and classical twins)
        # sVQ-GAM: spectrally regularized (exact roughness penalty, lambda by forward validation);
        # VQ-GAM (lambda = 0): the same model and circuits without the spectral penalty.
        fams = [("sVQ-GAM", lambda s: QuantumBank(Ztr.shape[1], N_Q, L_Q, seed=s), SEEDS, "vqgam", None),
                ("VQ-GAM (λ = 0)", lambda s: QuantumBank(Ztr.shape[1], N_Q, L_Q, seed=s), SEEDS, "vqgam0", 0.0),
                ("Fourier-GAM", lambda s: FourierBank(Ztr.shape[1], N_Q * L_Q, seed=s), [0], "fourier", None),
                ("Fourier-GAM (λ = 0)", lambda s: FourierBank(Ztr.shape[1], N_Q * L_Q, seed=s), [0], "fourier0", 0.0),
                ("P-spline GAM", lambda s: PSplineBank(Ztr.shape[1], doms, ds["cyclic"], seed=s), [0], "pspline", None)]
        if families:
            fams = [f for f in fams if f[0] in families]
        for label, fn, seeds, tag, fixed in fams:
            t1 = time.time()
            ms, MU, AL, lam, sc, hists = additive_family(fn, Ztr, Ltr, Dtr["O"], Dtr["y"], Zte, Lte, Dte["O"], Dte["y"],
                                                         doms, nval, seeds, fixed_lam=fixed)
            secs = time.time() - t1
            add(label, nb_draws(MU, AL), secs, {"lambda": lam, "n_params": ms[0].bank.n_params() + Ltr.shape[1] + 3,
                                                "phi": float(np.mean([float(m.phi) for m in ms]))})
            with open(mdir / f"{tag}_{name}_{year}.pkl", "wb") as f:
                pickle.dump(dict(states=[m.state_dict() for m in ms], enc=enc, lmu=lmu, lam=lam, lam_scores=sc,
                                 phi=[float(m.phi) for m in ms], N=N_Q, L=L_Q, K=N_Q * L_Q, p=Ztr.shape[1], doms=doms,
                                 cyclic=ds["cyclic"], loss=[h["loss"] for h in hists], nll=[h["nll"] for h in hists],
                                 pen=[h["pen"] for h in hists], seconds=secs), f)
            if label == "sVQ-GAM":
                for k, sd in enumerate(seeds):
                    S1 = nb_draws(MU[k:k + 1], AL[k:k + 1])
                    m1 = point_metrics(y_te, S1.mean(1), scale=scale, mape=(kind == "mort"))
                    m1.update(model=f"sVQ-GAM_seed{sd}", dataset=name, test_year=year, protocol=protocol,
                              CRPS=crps_samples(y_te, S1).mean())
                    rows.append(m1)

        if additive_only:
            print(f"== {protocol} {name} {year} additive models done in {time.time() - t0:.0f}s", flush=True)
            continue

        # ------------------------------------------------ NB-GLM (Serfling type)
        Zb_tr = np.column_stack([Dtr["Z"], Dtr["lag"]]); Zb_te = np.column_stack([Dte["Z"], Dte["lag"]])
        cyc_b = list(ds["cyclic"]) + [False]
        t1 = time.time()
        mu, a = B.nb_glm(Zb_tr, Ltr, Dtr["O"], Dtr["y"], Zb_te, Lte, Dte["O"], cyc_b)
        add("NB-GLM (Serfling)", nb_draws(mu[None], np.array([a])), time.time() - t1)

        # ------------------------------------------------ models on a transformed outcome
        tf = np.log if kind == "mort" else np.log1p
        ytr_t = tf(y_tr)
        Ftr = B.flat_features(Dtr["Z"], Ltr, ds["cyclic"])                 # ARIMAX, LSTM: no lagged outcome
        Fte = B.flat_features(Dte["Z"], Lte, ds["cyclic"])
        empty = np.zeros((len(Zb_tr), 0)), np.zeros((len(Zb_te), 0))
        Gtr = B.flat_features(Zb_tr, empty[0], cyc_b)                      # ML models: lagged outcome, no trend
        Gte = B.flat_features(Zb_te, empty[1], cyc_b)
        t1 = time.time(); m, s = B.pygam_gaussian(Zb_tr, Ltr, ytr_t, Zb_te, Lte, cyc_b)
        add("pyGAM (Gaussian)", gaussian_to_outcome(m, s, kind, rng), time.time() - t1)
        try:
            t1 = time.time(); m, s = B.arimax(ytr_t, Ftr, tf(y_te), Fte)
            add("ARIMAX-DHR", gaussian_to_outcome(np.asarray(m), np.asarray(s), kind, rng), time.time() - t1)
        except Exception as e:
            print("ARIMAX failed", e)
        t1 = time.time(); m, s = B.lgbm(Gtr, ytr_t, Gte)
        add("LightGBM", gaussian_to_outcome(m, s, kind, rng), time.time() - t1)
        t1 = time.time(); m, s = B.svr(Gtr, ytr_t, Gte, nval)
        add("SVR", gaussian_to_outcome(m, s, kind, rng), time.time() - t1)
        if "LSTM" not in skip:
            t1 = time.time()
            m, s = B.lstm(np.vstack([Ftr, Fte]), np.r_[ytr_t, tf(y_te)], len(ytr_t), window=8 if kind == "mort" else 4,
                          nval=nval)
            add("LSTM", gaussian_to_outcome(m, s, kind, rng), time.time() - t1)
        sd_p = np.std(np.diff(ytr_t))
        add("Persistence", gaussian_to_outcome(Dte["lag"], np.full(len(te), sd_p), kind, rng), 0.0)
        per = 52 if kind == "mort" else 12
        full = np.r_[y_tr, y_te]
        sn = full[len(y_tr) - per: len(full) - per]
        sd_s = np.std(tf(y_tr[per:]) - tf(y_tr[:-per]))
        add("Seasonal naive", gaussian_to_outcome(tf(sn), np.full(len(te), sd_s), kind, rng), 0.0)

        # ------------------------------------------------ quantum comparators (same information set)
        encb = AngleEncoder(cyc_b).fit(Zb_tr)
        Qtr, Qte = encb.transform(Zb_tr), encb.transform(Zb_te)
        if "QNN" not in skip:
            t1 = time.time(); m, s, npar = B.qnn(Qtr, ytr_t, Qte, L=3, nval=nval, epochs=300)
            add("QNN", gaussian_to_outcome(m, s, kind, rng), time.time() - t1, {"n_params": npar})
        if "QKRR" not in skip:
            t1 = time.time(); m, s, hp = B.qkrr(Qtr, ytr_t, Qte, nval=nval)
            add("Quantum kernel (QKRR)", gaussian_to_outcome(m, s, kind, rng), time.time() - t1)
        # naive VQ-GAM: shallow R_y/CNOT-chain smoothers, Z_0 readout, fixed output map, squared loss on the
        # min-max scaled outcome, COBYLA (4,000 evaluations), same inputs as the ML models
        if "Naive" not in skip:
            t1 = time.time()
            P_, R_ = [], []
            for sd in [0, 1, 2]:
                nv = NaiveVQGAM(Gtr.shape[1], maxiter=4000, seed=sd).fit(Gtr, y_tr)
                P_.append(nv.predict(Gte)); R_.append(y_tr - nv.predict(Gtr))
            P_ = np.array(P_)
            sdv = np.sqrt(np.var(np.concatenate(R_)) + P_.var(0))
            S = np.clip(P_.mean(0)[:, None] + sdv[:, None] * rng.standard_normal((len(te), N_DRAWS)), 0, None)
            add("Naive VQ-GAM", S, time.time() - t1, {"n_params": 1 + Gtr.shape[1] * 8})

        print(f"== {protocol} {name} {year} done in {time.time() - t0:.0f}s", flush=True)
        if not additive_only:
            _write_merged(out, name, pd.DataFrame(rows), pd.concat(preds))
    if additive_only and rows:
        # replace the additive-model rows of the refitted blocks in the existing result files
        new_m, new_p = pd.DataFrame(rows), pd.concat(preds)
        add_models = set(new_m.model)
        M = pd.read_csv(out / f"metrics_{name}.csv"); P = pd.read_csv(out / f"predictions_{name}.csv")
        keepM = ~(M.test_year.isin(new_m.test_year.unique()) & M.model.isin(add_models))
        keepP = ~(P.test_year.isin(new_p.test_year.unique()) & P.model.isin(add_models))
        pd.concat([M[keepM], new_m]).sort_values(["test_year"], kind="stable").to_csv(out / f"metrics_{name}.csv", index=False)
        pd.concat([P[keepP], new_p]).sort_values(["test_year", "date"], kind="stable").to_csv(
            out / f"predictions_{name}.csv", index=False)


if __name__ == "__main__":
    # python scripts/benchmark.py <protocol> <datasets...> [--years 2021,2023] [--additive-only]
    args = [a for a in sys.argv[1:]]
    years = None
    if "--years" in args:
        i = args.index("--years"); years = [int(y) for y in args[i + 1].split(",")]; del args[i:i + 2]
    additive_only = "--additive-only" in args
    args = [a for a in args if a != "--additive-only"]
    families = None
    if "--unpenalized-only" in args:          # add the VQ-GAM (lambda = 0) rows to existing result files
        additive_only, families = True, ["VQ-GAM (λ = 0)"]
        args = [a for a in args if a != "--unpenalized-only"]
    if "--fourier0-only" in args:             # add the unpenalized Fourier-GAM control (analysis of implicit bias)
        additive_only, families = True, ["Fourier-GAM (λ = 0)"]
        args = [a for a in args if a != "--fourier0-only"]
    skip = ()
    if "--skip" in args:                      # e.g. --skip LSTM,QNN (external validation: costly comparators)
        i = args.index("--skip"); skip = tuple(args[i + 1].split(",")); del args[i:i + 2]
    protocol = args[0]
    for nm in args[1:]:
        run(protocol, nm, years=years, additive_only=additive_only, families=families, skip=skip)
