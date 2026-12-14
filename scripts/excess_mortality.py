"""
Counterfactual (no-pandemic) baselines and excess mortality by altitude.

Expected deaths are predicted from weather, air quality and season only (no lagged outcome,
no COVID-19 term), with models fitted on pre-pandemic weeks (2018-W04 .. 2020-W09).
Sensitivity analysis: baseline fitted on pre-pandemic weeks plus 2023.
Excess = observed - expected; 95% intervals propagate the negative-binomial predictive
distribution (and, for sVQ-GAM, the 5-seed ensemble).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.data import load_cohort
from src.models import AngleEncoder, QuantumBank, PSplineBank, fit_additive, predict_additive
from src.baselines import nb_glm
from src.metrics import nb_samples
import statsmodels.api as sm

OUT = ROOT / "results/excess"
OUT.mkdir(parents=True, exist_ok=True)
SM = ["season", "TM", "TM_l13", "pm2_5"]
CYC = [True, False, False, False]
RNG = np.random.default_rng(5)
PERIODS = {"2020 (from W10)": ("2020-03-02", "2020-12-31"), "2021": ("2021-01-01", "2021-12-31"),
           "2022": ("2022-01-01", "2022-12-31"), "2023": ("2023-01-01", "2023-12-31")}


def run(cohort, scenario):
    d = load_cohort(cohort)
    pre = d.date < "2020-03-01"
    fit_mask = pre | (d.date >= "2023-01-01") if scenario.startswith("pre+2023") else pre
    tr, ev = d[fit_mask].reset_index(drop=True), d.reset_index(drop=True)
    enc = AngleEncoder(CYC).fit(tr[SM].values)
    Ztr, Zev = enc.transform(tr[SM].values), enc.transform(ev[SM].values)
    doms = [enc.domain(j) for j in range(4)]
    if scenario.endswith("trend"):
        mu_t = tr.trend.mean()
        Ltr, Lev = tr[["trend"]].values - mu_t, ev[["trend"]].values - mu_t
    else:
        Ltr, Lev = np.zeros((len(tr), 0)), np.zeros((len(ev), 0))
    Otr, Oev = np.log(tr.population.values), np.log(ev.population.values)
    ytr = tr.deaths.values.astype(float)
    out = {}
    # lambda by forward validation on the last 26 fitting weeks, separately for each additive model
    nval = 26
    GRID = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]

    def select(bank_fn):
        best = None
        for lam in GRID:
            m, _ = fit_additive(bank_fn(0), Ztr[:-nval], Ltr[:-nval], Otr[:-nval], ytr[:-nval], doms, lam, epochs=500, ar=False)
            mu, a = predict_additive(m, Ztr[-nval:], Ltr[-nval:], Otr[-nval:])
            v = float(m.nb_nll(torch.tensor(ytr[-nval:]), torch.log(torch.tensor(mu)), m.log_alpha).mean())
            best = (v, lam) if best is None or v < best[0] else best
        return best[1]
    lam = select(lambda s: QuantumBank(4, 3, 2, seed=s))
    MU, AL = [], []
    for sd in range(5):
        m, _ = fit_additive(QuantumBank(4, 3, 2, seed=sd), Ztr, Ltr, Otr, ytr, doms, lam, epochs=900, ar=False)
        mu, a = predict_additive(m, Zev, Lev, Oev)
        MU.append(mu); AL.append(a)
    out["sVQ-GAM"] = (np.array(MU), np.array(AL))
    lam_ps = select(lambda s: PSplineBank(4, doms, CYC))
    m, _ = fit_additive(PSplineBank(4, doms, CYC), Ztr, Ltr, Otr, ytr, doms, lam=lam_ps, epochs=900, ar=False)
    mu, a = predict_additive(m, Zev, Lev, Oev)
    out["P-spline GAM"] = (mu[None], np.array([a]))
    mu, a = nb_glm(tr[SM].values, Ltr, Otr, ytr, ev[SM].values, Lev, Oev, CYC)
    out["NB-GLM (Serfling)"] = (mu[None], np.array([a]))
    rows, series = [], []
    obs = ev.deaths.values
    for name, (MU, AL) in out.items():
        S = nb_samples(MU, AL, n=4000, rng=RNG)                 # expected deaths, predictive draws
        E = obs[:, None] - S
        series.append(pd.DataFrame(dict(cohort=cohort, scenario=scenario, model=name, date=ev.date, observed=obs,
                                        expected=MU.mean(0), exp_lo=np.quantile(S, 0.025, 1), exp_hi=np.quantile(S, 0.975, 1),
                                        excess=obs - MU.mean(0), population=ev.population)))
        # fit diagnostics on the non-pandemic fitting weeks
        rows.append(dict(cohort=cohort, scenario=scenario, model=name, period="fit-period MAPE (%)", lam_vq=lam, lam_ps=lam_ps,
                         excess=100 * np.mean(np.abs(obs[fit_mask.values] - MU.mean(0)[fit_mask.values]) / obs[fit_mask.values])))
        for pname, (a_, b_) in PERIODS.items():
            k = ((ev.date >= a_) & (ev.date <= b_)).values
            tot = E[k].sum(0)
            exp_tot = S[k].sum(0)
            pop = ev.population.values[k].mean()
            rows.append(dict(cohort=cohort, scenario=scenario, model=name, period=pname,
                             excess=np.mean(tot), lo=np.quantile(tot, 0.025), hi=np.quantile(tot, 0.975),
                             excess_per_100k=1e5 * np.mean(tot) / pop,
                             lo_per_100k=1e5 * np.quantile(tot, 0.025) / pop, hi_per_100k=1e5 * np.quantile(tot, 0.975) / pop,
                             p_score=100 * np.mean(tot / exp_tot), p_lo=100 * np.quantile(tot / exp_tot, 0.025),
                             p_hi=100 * np.quantile(tot / exp_tot, 0.975)))
        print(cohort, scenario, name, "lambda VQ", lam, "lambda PS", lam_ps, flush=True)
    return pd.DataFrame(rows), pd.concat(series)


if __name__ == "__main__":
    R, S = [], []
    for scen in ["pre-pandemic", "pre+2023", "pre+2023+trend"]:
        for c in ["low", "mid", "high"]:
            r, s = run(c, scen)
            R.append(r); S.append(s)
            pd.concat(R).to_csv(OUT / "excess_summary.csv", index=False)
            pd.concat(S).to_csv(OUT / "excess_weekly.csv", index=False)
    # external check: national P-scores (OWID, World Mortality Dataset / HMD based) vs. ours
    ow = pd.read_csv(ROOT / "data/raw/owid_covid_france.csv", parse_dates=["date"]).dropna(subset=["excess_mortality"])
    ours = pd.concat(S)
    ours = ours[(ours.model == "sVQ-GAM") & (ours.scenario == "pre-pandemic")].groupby("date")[["observed", "expected"]].sum()
    ours["p_score"] = 100 * (ours.observed - ours.expected) / ours.expected
    iso = ow.date.dt.isocalendar()
    ow["monday"] = [pd.Timestamp.fromisocalendar(int(y), int(w), 1) for y, w in zip(iso.year, iso.week)]
    j = ow.set_index("monday")[["excess_mortality"]].join(ours[["p_score"]], how="inner")
    j.to_csv(OUT / "owid_pscore_comparison.csv")
    print("weeks matched", len(j), "Pearson r", j.corr().iloc[0, 1])
