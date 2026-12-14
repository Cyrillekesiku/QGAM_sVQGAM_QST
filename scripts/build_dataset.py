"""
Builds the altitude-stratified weekly analysis datasets from the NUTS-3 panel.

Inputs (data/raw):
  nuts3_weekly_experiment_1_total_deaths_with_pm_weather_means.csv
      87 French NUTS-3 units (departements) x 313 ISO weeks (2018-W01 .. 2023-W52).
      Deaths: Eurostat demo_r_mwk3_ts; population/age: Eurostat demo_r_pjangrp3;
      GDP/employment: Eurostat nama_10r_3gdp / nama_10r_3empers;
      weather: Meteo-France daily station records (BASE/QUOT, RR-T-Vent), averaged
      over all stations of the departement and over the ISO week;
      PM2.5/PM10: CAMS European air-quality reanalysis (MOCAGE, validated, surface level),
      spatially averaged over the NUTS-3 polygon and over the ISO week.
  owid_covid_france.csv
      Our World in Data COVID-19 extract for France (WHO weekly reported deaths).

Outputs (data/processed):
  cohort_weekly_<cohort>.csv   population-weighted weekly series per altitude cohort
  cohort_summary.csv           descriptive table
  nuts3_cohort_assignment.csv  departement -> cohort map
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data/raw", ROOT / "data/processed"
PROC.mkdir(parents=True, exist_ok=True)

COHORTS = {"low": (-np.inf, 300.0), "mid": (300.0, 800.0), "high": (800.0, np.inf)}
WEATHER = ["TM", "TN", "TX", "TAMPLI", "RR", "DG", "FFM", "pm2_5", "pm10"]


def iso_monday(year, week):
    return pd.Timestamp.fromisocalendar(int(year), int(week), 1)


def load_panel():
    d = pd.read_csv(RAW / "nuts3_weekly_experiment_1_total_deaths_with_pm_weather_means.csv")
    d["date"] = [iso_monday(y, w) for y, w in zip(d.year, d.week)]
    d = d.sort_values(["nuts3_code", "date"]).reset_index(drop=True)
    # Weekly population: annual Eurostat value (1 January) interpolated linearly in time,
    # anchored at ISO week 1 of each year and extrapolated flat beyond the last anchor.
    out = []
    for code, g in d.groupby("nuts3_code"):
        g = g.copy()
        anchors = g.groupby("year").first()[["date", "population", "population_over_65"]]
        t_a = anchors["date"].map(pd.Timestamp.toordinal).values.astype(float)
        t = g["date"].map(pd.Timestamp.toordinal).values.astype(float)
        for c in ["population", "population_over_65"]:
            g[c + "_w"] = np.interp(t, t_a, anchors[c].values.astype(float))
        out.append(g)
    d = pd.concat(out, ignore_index=True)
    # The weekly ALTI field is the mean altitude of the stations that reported that week, so it
    # fluctuates; each departement is assigned once, by the median over 2018-2023 (filtering
    # week by week would let a departement move between cohorts).
    alt = d.groupby("nuts3_code").ALTI.median()
    lab = pd.Series(index=alt.index, dtype=object)
    for k, (lo, hi) in COHORTS.items():
        lab[(alt >= lo) & (alt < hi)] = k
    d["cohort"] = d.nuts3_code.map(lab)
    return d


def covid_series():
    f = pd.read_csv(RAW / "owid_covid_france.csv", parse_dates=["date"])
    pop = f.population.dropna().iloc[0]
    w = f.set_index("date").new_deaths.resample("W-SUN").sum(min_count=1)
    w = w[w.index <= "2023-07-02"]          # WHO weekly reporting in snapshot stops here
    iso = w.index.isocalendar()
    s = pd.DataFrame({"year": iso.year.values, "week": iso.week.values,
                      "covid_deaths": w.values})
    s["covid_deaths"] = s["covid_deaths"].fillna(0.0)
    s["covid_rate"] = 1e5 * s.covid_deaths / pop
    return s


def aggregate(d, cohort):
    g = d[d.cohort == cohort]
    rows = []
    for (y, w), x in g.groupby(["year", "week"]):
        p = x.population_w.values
        r = {"year": y, "week": w, "date": x.date.iloc[0],
             "deaths": x.total_deaths.sum(), "population": p.sum(),
             "pop65_share": x.population_over_65_w.sum() / p.sum(),
             "n_units": len(x)}
        for c in WEATHER:
            v = x[c].values
            m = ~np.isnan(v)
            r[c] = np.average(v[m], weights=p[m]) if m.any() else np.nan
        rows.append(r)
    a = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    a["rate"] = 1e5 * a.deaths / a.population
    return a


def add_features(a, cov):
    a = a.merge(cov[["year", "week", "covid_rate"]], on=["year", "week"], how="left")
    pre = a.date < "2020-01-01"
    a.loc[pre, "covid_rate"] = 0.0
    # Weeks after the end of WHO reporting: carry the last 4-week mean forward (documented limitation)
    last = a.covid_rate.last_valid_index()
    a.loc[a.index > last, "covid_rate"] = a.covid_rate.iloc[last - 3:last + 1].mean()
    a["covid_rate"] = a.covid_rate.fillna(0.0)
    # Operational covariate: trailing 3-week mean of reported COVID-19 deaths, lagged one week
    a["covid_l1"] = np.log1p(a.covid_rate.rolling(3, min_periods=1).mean().shift(1)).fillna(0.0)
    n_weeks = a.groupby("year").week.transform("max")
    a["season"] = 2 * np.pi * (a.week - 1) / n_weeks           # cyclic angle in [0, 2pi)
    a["week_sin"], a["week_cos"] = np.sin(a.season), np.cos(a.season)
    a["TM_l13"] = a.TM.shift(1).rolling(3).mean()                # lagged cold/heat exposure (conditional protocol)
    # operational protocol: only information available at the forecast origin (end of week t-1)
    a["TM_l1"] = a.TM.shift(1)
    a["TM_l24"] = a.TM.shift(2).rolling(3).mean()
    a["pm25_l1"] = a.pm2_5.shift(1)
    a["lograte"] = np.log(a.rate)
    a["lograte_l1"] = a.lograte.shift(1)
    a["rate_l1"] = a.rate.shift(1)
    a["rate_l52"] = a.rate.shift(52)
    a["trend"] = (a.date - pd.Timestamp("2018-01-01")).dt.days / 365.25
    a["period"] = np.select(
        [a.date < "2020-03-01", a.date < "2022-07-01"], ["pre-pandemic", "pandemic"], "post-acute")
    return a


def main():
    d = load_panel()
    a = d.groupby(["nuts3_code", "nuts3_name", "nuts2_code", "cohort"]).ALTI.median().reset_index()
    a.rename(columns={"ALTI": "station_altitude_median_m"}).to_csv(PROC / "nuts3_cohort_assignment.csv", index=False)
    cov = covid_series()
    summ = []
    for c in COHORTS:
        a = add_features(aggregate(d, c), cov)
        a.to_csv(PROC / f"cohort_weekly_{c}.csv", index=False)
        u = d[d.cohort == c]
        summ.append({
            "cohort": c, "n_nuts3": u.nuts3_code.nunique(),
            "station_altitude_mean_m": u.groupby("nuts3_code").ALTI.median().mean(),
            "station_altitude_range_m": "%.0f-%.0f" % (u.groupby("nuts3_code").ALTI.median().min(),
                                                       u.groupby("nuts3_code").ALTI.median().max()),
            "population_2018_millions": a.population.iloc[0] / 1e6,
            "pop65_share_2018": a.pop65_share.iloc[0],
            "total_deaths_2018_2023": a.deaths.sum(),
            "weekly_rate_mean": a.rate.mean(), "weekly_rate_sd": a.rate.std(),
            "weekly_rate_min": a.rate.min(), "weekly_rate_max": a.rate.max(),
            "TM_mean": a.TM.mean(), "pm25_mean": a.pm2_5.mean(), "frost_min_mean": a.DG.mean(),
        })
        print(c, a.shape, a.isna().sum()[a.isna().sum() > 0].to_dict())
    pd.DataFrame(summ).to_csv(PROC / "cohort_summary.csv", index=False)
    print(pd.DataFrame(summ).T)


if __name__ == "__main__":
    main()
