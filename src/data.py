"""Design matrices, forecasting protocols and temporal splits shared by every model.

Two forecasting protocols are evaluated (Methods, "Information available at the forecast origin"):

* operational:  every covariate is known at the forecast origin, i.e. at the end of period t-1:
                 weather and air quality enter with a lag of at least one period; the calendar
                 (season, trend, containment periods) is known in advance.
* conditional:  weather and air quality of the target period t are supplied (observed values);
                 this measures the skill of the model given perfect knowledge of the exposure,
                 an upper bound for a system that would ingest weather forecasts.

In both protocols the lagged outcome y_{t-1} and the COVID-19 covariate (lag 1) are known at the origin.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
PROTOCOLS = ("operational", "conditional")

# ----------------------------------------------------------------------------- French mortality
MORT_SMOOTH = {
    "conditional": ["season", "TM", "TM_l13", "pm2_5", "covid_l1"],
    "operational": ["season", "TM_l1", "TM_l24", "pm25_l1", "covid_l1"],
}
MORT_CYCLIC = [True, False, False, False, False]
MORT_LAG = "lograte_l1"
MORT_LIN = ["trend"]
MORT_LABELS = {
    "season": "Week of year", "TM": "Mean temperature, week t (°C)",
    "TM_l13": "Mean temperature, weeks t−1…t−3 (°C)", "pm2_5": "PM$_{2.5}$, week t (µg m$^{-3}$)",
    "TM_l1": "Mean temperature, week t−1 (°C)", "TM_l24": "Mean temperature, weeks t−2…t−4 (°C)",
    "pm25_l1": "PM$_{2.5}$, week t−1 (µg m$^{-3}$)",
    "lograte_l1": "log death rate, week t−1", "covid_l1": "COVID-19 deaths per 10$^5$, t−1"}
COHORT_NAMES = {"low": "Low altitude (<300 m)", "mid": "Mid altitude (300–800 m)", "high": "High altitude (≥800 m)"}
_ALL_MORT = sorted(set(MORT_SMOOTH["conditional"] + MORT_SMOOTH["operational"] + [MORT_LAG]))


def load_cohort(c):
    d = pd.read_csv(PROC / f"cohort_weekly_{c}.csv", parse_dates=["date"])
    # identical rows for both protocols (first four weeks of 2018 lost to lags)
    return d.dropna(subset=_ALL_MORT).reset_index(drop=True)


def mortality_design(d, protocol):
    return dict(Z=d[MORT_SMOOTH[protocol]].values.astype(float), lag=d[MORT_LAG].values.astype(float),
                L=d[MORT_LIN].values.astype(float), O=np.log(d.population.values),
                y=d.deaths.values.astype(float), pop=d.population.values.astype(float),
                rate=d.rate.values.astype(float), date=d.date.values)


def mortality_split(d, test_year):
    iso = d.date.dt.isocalendar().year
    return d[iso < test_year].reset_index(drop=True), d[iso == test_year].reset_index(drop=True)


# ----------------------------------------------------------------------------- Slovenian Lyme borreliosis
LYME_SMOOTH = {"conditional": ["season", "t2m_mean", "precip_total"],
               "operational": ["season", "t2m_l1", "precip_l1"]}
LYME_CYCLIC = [True, False, False]
LYME_LAG = "logcases_l1"
LYME_LIN = ["lockdown"]
LYME_LABELS = {"season": "Month of year", "t2m_mean": "Mean 2-m temperature, month m (°C)",
               "precip_total": "Precipitation, month m", "t2m_l1": "Mean 2-m temperature, month m−1 (°C)",
               "precip_l1": "Precipitation, month m−1", "logcases_l1": "log(1 + cases), month m−1"}
_ALL_LYME = ["season", "t2m_mean", "precip_total", "t2m_l1", "precip_l1", LYME_LAG]


def load_lyme(region):
    f = {"slovenska_bistrica": "Slovenska_Bistrica_lyme_climate_merged.csv",
         "podravje": "_podravje_standardised.csv"}[region]
    d = pd.read_csv(ROOT / "data/raw/slovenia" / f)
    d["date"] = pd.to_datetime(dict(year=d.year, month=d.month, day=1))
    d = d.sort_values("date").reset_index(drop=True)
    d["season"] = 2 * np.pi * (d.month - 1) / 12
    d["logcases_l1"] = np.log1p(d.cases.shift(1))
    d["t2m_l1"] = d.t2m_mean.shift(1)
    d["precip_l1"] = d.precip_total.shift(1)
    # COVID-19 containment in Slovenia: first lockdown (Mar-May 2020) and the
    # autumn-winter 2020/21 restrictions (Oct 2020 - Apr 2021); known in advance (announced policy)
    lock = ((d.date >= "2020-03-01") & (d.date <= "2020-05-31")) | ((d.date >= "2020-10-01") & (d.date <= "2021-04-30"))
    d["lockdown"] = lock.astype(float)
    return d.dropna(subset=_ALL_LYME).reset_index(drop=True)


def lyme_design(d, protocol):
    return dict(Z=d[LYME_SMOOTH[protocol]].values.astype(float), L=d[LYME_LIN].values.astype(float),
                lag=d[LYME_LAG].values.astype(float), O=np.zeros(len(d)), y=d.cases.values.astype(float),
                pop=np.full(len(d), 1e5), rate=d.cases.values.astype(float), date=d.date.values)


def lyme_split(d, test_year):
    return d[d.year < test_year].reset_index(drop=True), d[d.year == test_year].reset_index(drop=True)


# ----------------------------------------------------------------------------- external validation (public data)
# England and Wales (10 regions, 1993-2006) and Chicago (NMMAPS, 1987-2000); see scripts/build_external.py.
# No population denominator is available, so the outcome is the weekly death count (population fixed at 1e5,
# offset 0) and the linear trend absorbs slow changes in population size and age structure.
EXT_SMOOTH = {
    "ew": {"conditional": ["season", "TM", "TM_l13"], "operational": ["season", "TM_l1", "TM_l24"]},
    "chicago": {"conditional": ["season", "TM", "TM_l13", "PM10", "O3"],
                "operational": ["season", "TM_l1", "TM_l24", "PM10_l1", "O3_l1"]},
}
EXT_LABELS = dict(MORT_LABELS, PM10="PM$_{10}$, week t (µg m$^{-3}$)", O3="O$_3$, week t (ppb)",
                  PM10_l1="PM$_{10}$, week t−1 (µg m$^{-3}$)", O3_l1="O$_3$, week t−1 (ppb)",
                  lograte_l1="log deaths, week t−1")
EW_REGIONS = ["north_east", "north_west", "yorkshire", "east_midlands", "west_midlands", "east", "london",
              "south_east", "south_west", "wales"]
EXT_YEARS = {"ew": [2003, 2004, 2005, 2006], "chicago": [1995, 1996, 1997, 1998, 1999, 2000]}
EXTERNAL = [f"ew_{r}" for r in EW_REGIONS] + ["chicago"]


def _ext_family(name):
    return "chicago" if name == "chicago" else "ew"


def load_external(name):
    fam = _ext_family(name)
    d = pd.read_csv(PROC / "external" / f"{name}.csv", parse_dates=["date"])
    cols = sorted(set(EXT_SMOOTH[fam]["conditional"] + EXT_SMOOTH[fam]["operational"] + [MORT_LAG]))
    return d.dropna(subset=cols).reset_index(drop=True)


def external_design(d, protocol, name):
    fam = _ext_family(name)
    return dict(Z=d[EXT_SMOOTH[fam][protocol]].values.astype(float), lag=d[MORT_LAG].values.astype(float),
                L=d[MORT_LIN].values.astype(float), O=np.log(d.population.values),
                y=d.deaths.values.astype(float), pop=d.population.values.astype(float),
                rate=d.rate.values.astype(float), date=d.date.values)


DATASETS = {"low": ("mort", [2021, 2022, 2023]), "mid": ("mort", [2021, 2022, 2023]),
            "high": ("mort", [2021, 2022, 2023]), "slovenska_bistrica": ("lyme", [2020, 2021, 2022]),
            "podravje": ("lyme", [2019, 2020])}
DATASETS.update({n: ("ext", EXT_YEARS[_ext_family(n)]) for n in EXTERNAL})


def get_dataset(name, protocol="conditional"):
    assert protocol in PROTOCOLS
    kind, years = DATASETS[name]
    if kind == "ext":
        fam = _ext_family(name)
        smooth = EXT_SMOOTH[fam][protocol]
        # 'mort' semantics downstream: weekly counts, 26-week validation block, log scale, period 52
        return dict(kind="mort", df=load_external(name), design=lambda d: external_design(d, protocol, name),
                    split=mortality_split, cyclic=[True] + [False] * (len(smooth) - 1), smooth=smooth, lin=MORT_LIN,
                    labels=EXT_LABELS, years=years, lagname=MORT_LAG, protocol=protocol, external=True)
    if kind == "mort":
        return dict(kind=kind, df=load_cohort(name), design=lambda d: mortality_design(d, protocol),
                    split=mortality_split, cyclic=MORT_CYCLIC, smooth=MORT_SMOOTH[protocol], lin=MORT_LIN,
                    labels=MORT_LABELS, years=years, lagname=MORT_LAG, protocol=protocol)
    return dict(kind=kind, df=load_lyme(name), design=lambda d: lyme_design(d, protocol), split=lyme_split,
                cyclic=LYME_CYCLIC, smooth=LYME_SMOOTH[protocol], lin=LYME_LIN, labels=LYME_LABELS,
                years=years, lagname=LYME_LAG, protocol=protocol)
