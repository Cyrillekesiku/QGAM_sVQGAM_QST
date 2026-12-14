"""
Weekly analysis series of the two external validation datasets.

Both sources are public and have been used as reference data in the methodological literature on
temperature-mortality time series (distributed lag non-linear models):

* England and Wales, 10 government office regions, daily all-cause deaths and daily mean, minimum and
  maximum temperature, dew point and relative humidity, 1993-2006 (Office for National Statistics deaths;
  British Atmospheric Data Centre weather), distributed as `regEngWales.csv` with
  Gasparrini A, Armstrong B, Kenward MG, Stat. Med. 31 (2012) 3821-39.
  Source: https://github.com/gasparrini/2012_gasparrini_StatMed_Rcodedata
* Chicago, daily non-accidental deaths, temperature, dew point, PM10 and ozone, 1987-2000, from the
  National Morbidity, Mortality and Air Pollution Study (NMMAPS), distributed as `chicagoNMMAPS` in the
  R package dlnm (Gasparrini A, J. Stat. Softw. 43 (2011) 1-20).
  Source: https://github.com/cran/dlnm (data/chicagoNMMAPS.rda)

Daily values are aggregated to ISO weeks (deaths summed, environmental variables averaged over the
available days); incomplete weeks at the ends of the series are dropped.  The lagged covariates mirror
those of the French series (see src/data.py): current-week temperature, mean of the three preceding weeks,
and one-week lags for the operational protocol.

Usage: python scripts/build_external.py [--download]
"""
import sys
import hashlib
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/external"
PROC = ROOT / "data/processed/external"
URLS = {
    "regEngWales.csv": "https://raw.githubusercontent.com/gasparrini/2012_gasparrini_StatMed_Rcodedata/master/regEngWales.csv",
    "chicagoNMMAPS.rda": "https://raw.githubusercontent.com/cran/dlnm/master/data/chicagoNMMAPS.rda",
}
EW_SLUG = {"N-East": "north_east", "N-West": "north_west", "York&Hum": "yorkshire", "E-Mid": "east_midlands",
           "W-Mid": "west_midlands", "East": "east", "London": "london", "S-East": "south_east",
           "S-West": "south_west", "Wales": "wales"}


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for f, u in URLS.items():
        if not (RAW / f).exists():
            print("downloading", u)
            urllib.request.urlretrieve(u, RAW / f)


def weekly(daily, env_cols, death_col="death"):
    d = daily.copy()
    iso = d.date.dt.isocalendar()
    d["iy"], d["iw"] = iso.year.astype(int), iso.week.astype(int)
    agg = {death_col: "sum", "date": ["min", "count"]}
    agg.update({c: "mean" for c in env_cols})
    w = d.groupby(["iy", "iw"]).agg(agg)
    w.columns = ["deaths", "date", "ndays"] + env_cols
    w = w[w.ndays == 7].reset_index().rename(columns={"iy": "year", "iw": "week"})
    w = w.sort_values("date").reset_index(drop=True)
    w["season"] = 2 * np.pi * (w.week - 1) / 52                                 # ISO week as an angle (as for France)
    w["population"] = 1e5                                                      # no denominator: outcome = weekly deaths
    w["rate"] = w.deaths
    w["TM_l1"] = w.TM.shift(1)
    w["TM_l13"] = (w.TM.shift(1) + w.TM.shift(2) + w.TM.shift(3)) / 3
    w["TM_l24"] = (w.TM.shift(2) + w.TM.shift(3) + w.TM.shift(4)) / 3
    w["lograte"] = np.log(w.rate)
    w["lograte_l1"] = w.lograte.shift(1)
    w["trend"] = (w.date - w.date.iloc[0]).dt.days / 365.25 / 10            # decades since start
    return w


def build():
    PROC.mkdir(parents=True, exist_ok=True)
    # ---------------------------------------------------------------- England and Wales
    e = pd.read_csv(RAW / "regEngWales.csv", parse_dates=["date"])
    e = e.rename(columns={"tmean": "TM", "dewp": "DP", "rh": "RH"})
    summ = []
    for reg, slug in EW_SLUG.items():
        d = e[e.regnames == reg].sort_values("date")
        w = weekly(d, ["TM", "DP", "RH"])
        w["DP_l1"] = w.DP.shift(1)
        w.to_csv(PROC / f"ew_{slug}.csv", index=False)
        summ.append(dict(dataset=f"ew_{slug}", name=reg, weeks=len(w), start=w.date.min().date(), end=w.date.max().date(),
                         deaths_per_week=w.deaths.mean(), cv=w.deaths.std() / w.deaths.mean(), TM_mean=w.TM.mean(),
                         TM_min=w.TM.min(), TM_max=w.TM.max()))
    # ---------------------------------------------------------------- Chicago NMMAPS
    import pyreadr
    c = pyreadr.read_r(str(RAW / "chicagoNMMAPS.rda"))["chicagoNMMAPS"]
    c["date"] = pd.to_datetime(c.date)
    c = c.rename(columns={"temp": "TM", "pm10": "PM10", "o3": "O3"})
    c["DP"] = (c.dptp - 32) * 5 / 9                                           # dew point, deg F -> deg C
    w = weekly(c, ["TM", "DP", "PM10", "O3"])
    w["PM10"] = w.PM10.interpolate(limit=2)                                    # weeks with no PM10 day (rare)
    w["PM10_l1"], w["O3_l1"] = w.PM10.shift(1), w.O3.shift(1)
    w.to_csv(PROC / "chicago.csv", index=False)
    summ.append(dict(dataset="chicago", name="Chicago", weeks=len(w), start=w.date.min().date(), end=w.date.max().date(),
                     deaths_per_week=w.deaths.mean(), cv=w.deaths.std() / w.deaths.mean(), TM_mean=w.TM.mean(),
                     TM_min=w.TM.min(), TM_max=w.TM.max()))
    s = pd.DataFrame(summ)
    s.to_csv(PROC / "external_summary.csv", index=False)
    print(s.round(2).to_string())
    with open(ROOT / "data/SHA256SUMS_external.txt", "w") as f:
        for p in sorted(list(RAW.glob("*")) + list(PROC.glob("*.csv"))):
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT / 'data')}\n")


if __name__ == "__main__":
    if "--download" in sys.argv:
        download()
    build()
