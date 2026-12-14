"""Descriptive LaTeX table of the external validation series (weekly, ISO weeks)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed/external"
NAMES = {"ew_north_east": "North East", "ew_north_west": "North West", "ew_yorkshire": "Yorkshire and the Humber",
         "ew_east_midlands": "East Midlands", "ew_west_midlands": "West Midlands", "ew_east": "East of England",
         "ew_london": "London", "ew_south_east": "South East", "ew_south_west": "South West", "ew_wales": "Wales",
         "chicago": "Chicago"}
rows = []
for ds, nm in NAMES.items():
    d = pd.read_csv(PROC / f"{ds}.csv", parse_dates=["date"])
    s = d.set_index("date").deaths
    wk = d.week.values
    winter = d.deaths[np.isin(wk, [1, 2, 3, 4, 5, 6, 7, 8, 49, 50, 51, 52, 53])].mean()
    summer = d.deaths[np.isin(wk, list(range(23, 36)))].mean()
    rho = pd.Series(d.deaths).corr(pd.Series(d.TM), method="spearman")
    peak = d.loc[d.deaths.idxmax()]
    rows.append(dict(name=nm, period=f"{d.date.min().year}--{d.date.max().year}", weeks=len(d),
                     mean=d.deaths.mean(), sd=d.deaths.std(), ratio=winter / summer, tm=d.TM.mean(),
                     tmin=d.TM.min(), tmax=d.TM.max(), rho=rho,
                     peak=f"{int(peak.deaths)} ({peak.date.day} {peak.date:%b %Y})"))
T = pd.DataFrame(rows)
T.to_csv(ROOT / "results/external/external_data_summary.csv", index=False)
lines = [r"\begin{table}[h]",
         r"\caption{External validation series (ISO weeks). England and Wales: all-cause deaths by government office "
         r"region; Chicago: non-accidental deaths (NMMAPS). Winter, ISO weeks 49--8; summer, weeks 23--35. "
         r"$\rho$, Spearman correlation between weekly deaths and weekly mean temperature. Test years: 2003--2006 "
         r"(England and Wales) and 1995--2000 (Chicago).}",
         r"\label{tab:ext_data}", r"\centering", r"\scriptsize",
         r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{@{}lcccccccl@{}}", r"\toprule",
         r"Series & Period & Weeks & Deaths per week, & Winter/summer & Temperature, \textdegree C & $\rho$ & Highest week \\",
         r" & & & mean (s.d.) & ratio & mean (min, max) & & (week beginning) \\", r"\midrule"]
for r in rows:
    lines.append(f"{r['name']} & {r['period']} & {r['weeks']} & {r['mean']:.0f} ({r['sd']:.0f}) & {r['ratio']:.2f} & "
                 f"${r['tm']:.1f}$ (${r['tmin']:.1f}$, ${r['tmax']:.1f}$) & ${r['rho']:+.2f}$ & {r['peak']} \\\\")
    if r["name"] == "Wales":
        lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
(ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
(ROOT / "results/tables/ext_table_data.tex").write_text("\n".join(lines) + "\n")
print(T.round(2).to_string())
