"""
Is there anything in the data that the quantum models capture and the classical
models do not?  Four complementary analyses on the per-forecast results of benchmark.py:

 A. Forecast encompassing (Harvey, Leybourne & Newbold 1998).  H0: forecast 1 encompasses forecast 2, i.e. the
    errors of 2 carry no information beyond those of 1.  Statistic d_t = e1_t (e1_t - e2_t); HAC (Bartlett) variance,
    HLN small-sample correction, one-sided t_{n-1}.  Both directions for every pair; Holm within dataset x protocol.
 B. Regime-conditional accuracy.  Relative difference in mean CRPS within regimes defined by the conditions of the
    target period (epidemic weeks, heat and cold extremes, covariates outside the training range, season), with
    circular moving-block bootstrap intervals over the whole series and Benjamini-Hochberg control over all tests.
 C. Implicit bias of the parametrization.  VQ-GAM (lambda = 0) against Fourier-GAM (lambda = 0): same function class,
    same likelihood, no penalty.  Accuracy, training NLL and exact roughness of the fitted smoothers.
 D. Function-level identity.  Final-window Fourier-GAM refitted with the smoothing parameter of the sVQ-GAM;
    sup-norm distance between the fitted log rate-ratio curves relative to the sVQ-GAM bootstrap band.

Outputs: results/specificity/*.csv
"""
import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.data import get_dataset
from src.models import AngleEncoder, FourierBank, AdditiveNB, fit_additive, predict_additive, DELTA
from src.metrics import crps_samples, nb_samples
from src.analysis import load_vqgam, load_fourier, partial_effect

OUT = ROOT / "results/specificity"
DS = ["low", "mid", "high", "slovenska_bistrica", "podravje"]
BASE = ROOT / "results"
if "--external" in sys.argv:                 # analyses A, E, F, G on the external validation (England and Wales, Chicago)
    from src.data import EXTERNAL
    sys.argv.remove("--external")
    DS, BASE, OUT = list(EXTERNAL), ROOT / "results/external", ROOT / "results/external/specificity"
OUT.mkdir(parents=True, exist_ok=True)
FINAL = {"low": 2023, "mid": 2023, "high": 2023, "slovenska_bistrica": 2022, "podravje": 2020}
SV, V0, F, F0, PS = "sVQ-GAM", "VQ-GAM (λ = 0)", "Fourier-GAM", "Fourier-GAM (λ = 0)", "P-spline GAM"
PAIRS = [(SV, F), (SV, PS), (SV, "ARIMAX-DHR"), (SV, "NB-GLM (Serfling)"), (V0, F0),
         ("Quantum kernel (QKRR)", "SVR"), ("QNN", "LSTM"), ("QNN", "LightGBM")]
B = 2000


def preds(p):
    return pd.concat([pd.read_csv(BASE / f"benchmark/{p}/predictions_{d}.csv") for d in DS])


def hac_var(d, lag):
    d = d - d.mean(); n = len(d)
    v = d @ d / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return v


def encompassing(e1, e2):
    """H0: forecast 1 encompasses forecast 2.  Returns HLN-corrected statistic and one-sided P."""
    d = e1 * (e1 - e2); n = len(d); h = 1
    lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    v = hac_var(d, lag)
    stat = d.mean() / np.sqrt(v / n)
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 1 - stats.t.cdf(stat, n - 1)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def bh(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p); q = np.empty(m); prev = 1
    for r in range(m - 1, -1, -1):
        i = o[r]; prev = min(prev, p[i] * m / (r + 1)); q[i] = prev
    return q


def analysis_A():
    rows = []
    for prot in ("operational", "conditional"):
        P = preds(prot)
        for d in DS:
            g = P[P.dataset == d]
            sub = []
            for a, b in PAIRS:
                A_ = g[g.model == a].sort_values("date"); B_ = g[g.model == b].sort_values("date")
                if A_.empty or B_.empty:
                    continue
                y = A_.y.values; e1 = y - A_["mean"].values; e2 = y - B_["mean"].values
                for (n1, n2, x1, x2) in [(a, b, e1, e2), (b, a, e2, e1)]:
                    s, pv = encompassing(x1, x2)
                    w = np.clip(np.dot(x1, x1 - x2) / np.dot(x1 - x2, x1 - x2), 0, 1)   # optimal weight on model 2
                    sub.append(dict(protocol=prot, dataset=d, encompassing=n1, encompassed=n2, n=len(y),
                                    stat=s, p=pv, weight_on_encompassed=w, error_corr=np.corrcoef(e1, e2)[0, 1]))
            ps = holm([r["p"] for r in sub])
            for r, q in zip(sub, ps):
                r["p_holm"] = q
            rows += sub
    T = pd.DataFrame(rows); T.to_csv(OUT / "A_encompassing.csv", index=False)
    return T


def regimes(name, prot, year, dates):
    ds = get_dataset(name, prot)
    tr, te = ds["split"](ds["df"], year)
    te = te.set_index(pd.to_datetime(te.date).dt.strftime("%Y-%m-%d")).loc[dates]
    R = {}
    if ds["kind"] == "mort":
        R["epidemic weeks (≥1 COVID-19 death/10^5)"] = (np.expm1(te.covid_l1) >= 1).values
        R["heat (T ≥ training P95)"] = (te.TM >= tr.TM.quantile(0.95)).values
        R["cold (T ≤ training P5)"] = (te.TM <= tr.TM.quantile(0.05)).values
        R["winter (Dec–Feb)"] = pd.to_datetime(te.index).month.isin([12, 1, 2])
    else:
        R["summer (Jun–Aug)"] = pd.to_datetime(te.index).month.isin([6, 7, 8])
        R["warm extreme (T ≥ training P95)"] = (te.t2m_mean >= tr.t2m_mean.quantile(0.95)).values
    out = np.zeros(len(te), bool)
    for f in ds["smooth"]:
        if f == "season":
            continue
        out |= ((te[f] < tr[f].min()) | (te[f] > tr[f].max())).values
    R["covariate outside training range"] = out
    R["all forecasts"] = np.ones(len(te), bool)
    return R


def analysis_B():
    rows = []
    rng = np.random.default_rng(11)
    for prot in ("operational", "conditional"):
        P = preds(prot)
        for d in DS:
            g = P[P.dataset == d]
            ref = g[g.model == SV].sort_values(["test_year", "date"]).reset_index(drop=True)
            masks = {}
            for yr in sorted(ref.test_year.unique()):
                r = regimes(d, prot, yr, ref[ref.test_year == yr].date.tolist())
                for k, v in r.items():
                    masks.setdefault(k, []).append(np.asarray(v))
            masks = {k: np.concatenate(v) for k, v in masks.items()}
            n = len(ref); blk = 8 if d in ("low", "mid", "high") else 3
            starts = rng.integers(0, n, size=(B, int(np.ceil(n / blk))))
            idx = ((starts[:, :, None] + np.arange(blk)) % n).reshape(B, -1)[:, :n]
            for cmp in (F, PS, "ARIMAX-DHR"):
                c = g[g.model == cmp].sort_values(["test_year", "date"]).reset_index(drop=True)
                a, b = ref.crps.values, c.crps.values
                for reg, m in masks.items():
                    k = m.sum()
                    if k < 6:
                        continue
                    est = 100 * (a[m].mean() / b[m].mean() - 1)
                    bs = []
                    for ii in idx:
                        mm = m[ii]
                        if mm.sum() < 3:
                            continue
                        bs.append(100 * (a[ii][mm].mean() / b[ii][mm].mean() - 1))
                    bs = np.array(bs)
                    p2 = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
                    rows.append(dict(protocol=prot, dataset=d, comparator=cmp, regime=reg, n=int(k), rel_diff_pct=est,
                                     ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5), p_boot=max(p2, 1 / B)))
    T = pd.DataFrame(rows)
    T["q_bh"] = bh(T.p_boot.values)
    T.to_csv(OUT / "B_regimes.csv", index=False)
    return T


def fourier_models(name, year, prot, tag):
    P = pickle.load(open(BASE / f"models/{prot}/{tag}_{name}_{year}.pkl", "rb"))
    ds = get_dataset(name, prot)
    ms = []
    for st in P["states"]:
        m = AdditiveNB(FourierBank(P["p"], P["K"]), len(ds["lin"]), P["doms"]); m.load_state_dict(st); ms.append(m)
    return ms, P


def analysis_C():
    rows = []
    for prot in ("operational", "conditional"):
        for d in DS:
            ds = get_dataset(d, prot)
            for yr in ds["years"]:
                qm, Pq = load_vqgam(d, yr, prot, "vqgam0")
                fm, Pf = fourier_models(d, yr, prot, "fourier0")
                with torch.no_grad():
                    Jq = np.mean([m.roughness().numpy() for m in qm], 0); Jf = fm[0].roughness().numpy()
                rows.append(dict(protocol=prot, dataset=d, test_year=yr,
                                 train_nll_VQ0=np.mean([h[-1] for h in Pq["nll"]]), train_nll_F0=Pf["nll"][0][-1],
                                 median_roughness_ratio_VQ0_over_F0=float(np.median(Jq / Jf))))
    T = pd.DataFrame(rows)
    M = []
    for prot in ("operational", "conditional"):
        for d in DS:
            m = pd.read_csv(BASE / f"benchmark/{prot}/metrics_{d}.csv")
            M.append(m[m.model.isin([V0, F0])][["protocol", "dataset", "test_year", "model", "CRPS"]])
    W = pd.concat(M).pivot_table(index=["protocol", "dataset", "test_year"], columns="model", values="CRPS").reset_index()
    T = T.merge(W, on=["protocol", "dataset", "test_year"])
    T["crps_ratio_VQ0_over_F0"] = T[V0] / T[F0]
    T.to_csv(OUT / "C_implicit_bias.csv", index=False)
    return T


def analysis_D():
    rows = []
    for d, yr in FINAL.items():
        ds = get_dataset(d, "conditional")
        tr, _ = ds["split"](ds["df"], yr)
        D = ds["design"](tr)
        qm, P = load_vqgam(d, yr, "conditional")
        enc, lmu, doms = P["enc"], P["lmu"], P["doms"]
        Z = enc.transform(D["Z"]); L = D["L"] - lmu
        fm, _ = fit_additive(FourierBank(Z.shape[1], 6, seed=0), Z, L, D["O"], D["y"], doms, P["lam"], epochs=700)
        A = np.load(ROOT / f"results/bootstrap/curves_{d}.npz")
        for j, f in enumerate(ds["smooth"]):
            x = A[f"x_{f}"]
            g = x if ds["cyclic"][j] else DELTA + (np.pi - 2 * DELTA) * (x - enc.lo[j]) / (enc.hi[j] - enc.lo[j])
            with torch.no_grad():
                fq = np.mean([partial_effect(m, j, g) for m in qm], 0)
                ff = partial_effect(fm, j, g)
            band = np.percentile(A[f"vq_{f}"], 97.5, 0) - np.percentile(A[f"vq_{f}"], 2.5, 0)
            rows.append(dict(dataset=d, smoother=f, lam=P["lam"], sup_abs_diff_logRR=float(np.max(np.abs(fq - ff))),
                             median_band_width_logRR=float(np.median(band)),
                             ratio=float(np.max(np.abs(fq - ff)) / np.median(band))))
    T = pd.DataFrame(rows); T.to_csv(OUT / "D_function_identity.csv", index=False)
    return T


def block(name, prot, year):
    """Design of one benchmark block exactly as in benchmark.py."""
    ds = get_dataset(name, prot)
    tr, te = ds["split"](ds["df"], year)
    Dtr, Dte = ds["design"](tr), ds["design"](te)
    enc = AngleEncoder(ds["cyclic"]).fit(Dtr["Z"])
    Ztr, Zte = enc.transform(Dtr["Z"]), enc.transform(Dte["Z"])
    doms = [enc.domain(j) for j in range(Ztr.shape[1])]
    lmu = Dtr["L"].mean(0)
    Ltr, Lte = Dtr["L"] - lmu, Dte["L"] - lmu
    Zc, Lc = np.vstack([Ztr[-1:], Zte]), np.vstack([Ltr[-1:], Lte])
    Oc, yc = np.r_[Dtr["O"][-1:], Dte["O"]], np.r_[Dtr["y"][-1:], Dte["y"]]
    return dict(kind=ds["kind"], Ztr=Ztr, Ltr=Ltr, Otr=Dtr["O"], ytr=Dtr["y"], Zc=Zc, Lc=Lc, Oc=Oc, yc=yc,
                y_te=Dte["rate"], pop=Dte["pop"], doms=doms, dates=pd.to_datetime(Dte["date"]).strftime("%Y-%m-%d"))


def crps_of(b, MU, AL, rng):
    S = nb_samples(np.atleast_2d(MU), np.atleast_1d(AL), n=4000, rng=rng)
    if b["kind"] == "mort":
        S = 1e5 * S / b["pop"][:, None]
    return crps_samples(b["y_te"], S)


def analysis_E():
    """Fourier-GAM refitted with the smoothing parameter selected for the sVQ-GAM (matched lambda)."""
    rows, prs = [], []
    rng = np.random.default_rng(5)
    for prot in ("operational", "conditional"):
        P = preds(prot)
        for d in DS:
            for yr in get_dataset(d, prot)["years"]:
                b = block(d, prot, yr)
                lam = pickle.load(open(BASE / f"models/{prot}/vqgam_{d}_{yr}.pkl", "rb"))["lam"]
                m, _ = fit_additive(FourierBank(b["Ztr"].shape[1], 6, seed=0), b["Ztr"], b["Ltr"], b["Otr"], b["ytr"],
                                    b["doms"], lam, epochs=700)
                mu, a = predict_additive(m, b["Zc"], b["Lc"], b["Oc"], b["yc"])
                c = crps_of(b, mu, a, rng)
                q = P[(P.dataset == d) & (P.test_year == yr) & (P.model == SV)].sort_values("date")
                prs.append(pd.DataFrame(dict(protocol=prot, dataset=d, test_year=yr, date=list(b["dates"]),
                                             crps_matched=c, crps_svq=q.crps.values)))
                rows.append(dict(protocol=prot, dataset=d, test_year=yr, lam=lam, crps_svq=q.crps.mean(),
                                 crps_fourier_matched=c.mean()))
            print(prot, d, flush=True)
    T = pd.DataFrame(rows); T["ratio"] = T.crps_svq / T.crps_fourier_matched
    T.to_csv(OUT / "E_matched_lambda.csv", index=False)
    pd.concat(prs).to_csv(OUT / "E_matched_lambda_per_forecast.csv", index=False)
    return T


def analysis_F():
    """Implicit bias: each unpenalized VQ-GAM member against an unpenalized Fourier-GAM from the same seed,
    early-stopped at the training NLL reached by that member."""
    rows = []
    rng = np.random.default_rng(6)
    for prot in ("operational", "conditional"):
        for d in DS:
            for yr in get_dataset(d, prot)["years"]:
                b = block(d, prot, yr)
                qm, Pq = load_vqgam(d, yr, prot, "vqgam0")
                for k, m in enumerate(qm):
                    target = Pq["nll"][k][-1]
                    mu, a = predict_additive(m, b["Zc"], b["Lc"], b["Oc"], b["yc"])
                    cq = crps_of(b, mu, a, rng).mean()
                    fm, h = fit_additive(FourierBank(b["Ztr"].shape[1], 6, seed=k), b["Ztr"], b["Ltr"], b["Otr"],
                                         b["ytr"], b["doms"], 0.0, epochs=700, stop_nll=target)
                    mu, a = predict_additive(fm, b["Zc"], b["Lc"], b["Oc"], b["yc"])
                    cf = crps_of(b, mu, a, rng).mean()
                    with torch.no_grad():
                        Jq, Jf = m.roughness().numpy(), fm.roughness().numpy()
                    rows.append(dict(protocol=prot, dataset=d, test_year=yr, member=k, nll_target=target,
                                     nll_fourier_es=h["nll"][-1], epochs_fourier_es=len(h["nll"]), crps_vq0=cq,
                                     crps_fourier_es=cf, roughness_ratio=float(np.median(Jq / Jf))))
            print(prot, d, flush=True)
    T = pd.DataFrame(rows); T["ratio"] = T.crps_vq0 / T.crps_fourier_es
    T.to_csv(OUT / "F_implicit_bias_early_stopping.csv", index=False)
    return T


def analysis_G():
    """Exact transfer: every fitted sVQ-GAM member is rewritten as a Fourier-GAM by computing the Fourier coefficients
    of its smoothers from 2K+1 circuit evaluations (Theorem 2); the penalized objective and all forecasts are compared."""
    import math
    from src.models import fourier_coefficients, _t, RT
    rows = []
    for prot in ("operational", "conditional"):
        for d in DS:
            for yr in get_dataset(d, prot)["years"]:
                b = block(d, prot, yr)
                qm, Pq = load_vqgam(d, yr, prot, "vqgam")
                lam = Pq["lam"]
                Z, Lx, O, y = _t(b["Ztr"]), _t(b["Ltr"]), _t(b["Otr"]), _t(b["ytr"])

                def obj(m):
                    F_ = m.bank(Z); s_ = m.structural(Z, Lx, O, F=F_, c=F_.mean(0)); eta = m.one_step(s_, y)
                    return float(m.nb_nll(y[1:], eta, m.log_alpha).mean() + lam * m.roughness().sum())
                for k, q in enumerate(qm):
                    K = q.bank.K; n = 2 * K + 1; u = 2 * math.pi * torch.arange(n, dtype=RT) / n
                    with torch.no_grad():
                        c = fourier_coefficients(q.bank(u[:, None].repeat(1, q.bank.p)))
                        fb = FourierBank(q.bank.p, K); fb.a.copy_(2 * c[1:K + 1].real.T); fb.b.copy_(-2 * c[1:K + 1].imag.T)
                        m = AdditiveNB(fb, len(q.beta), b["doms"])
                        for nm in ["b0", "beta", "log_alpha", "phi_raw"]:
                            getattr(m, nm).copy_(getattr(q, nm))
                        m.center.copy_(m.bank(Z).mean(0))
                        lq, lf = obj(q), obj(m)
                        mq, _ = predict_additive(q, b["Zc"], b["Lc"], b["Oc"], b["yc"])
                        mf, _ = predict_additive(m, b["Zc"], b["Lc"], b["Oc"], b["yc"])
                    rows.append(dict(protocol=prot, dataset=d, test_year=yr, member=k, loss_quantum=lq, loss_fourier=lf,
                                     abs_loss_diff=abs(lq - lf), max_rel_forecast_diff=float(np.max(np.abs(mf / mq - 1)))))
    T = pd.DataFrame(rows); T.to_csv(OUT / "G_exact_transfer.csv", index=False)
    print("max |loss diff|", T.abs_loss_diff.max(), "max rel forecast diff", T.max_rel_forecast_diff.max(), "n", len(T))
    return T


if __name__ == "__main__":
    which = sys.argv[1:] or ["A", "B", "C", "D"]
    pd.set_option("display.width", 250)
    for w in which:
        T = {"A": analysis_A, "B": analysis_B, "C": analysis_C, "D": analysis_D, "E": analysis_E, "F": analysis_F, "G": analysis_G}[w]()
        print(w); print(T.round(4).to_string()); print(flush=True)
