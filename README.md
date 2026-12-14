<<<<<<< HEAD
# Quantum circuits as penalized smoothers

> **Quantum circuits as penalized smoothers: exact spectral regularization and classical equivalence of variational
> quantum generalized additive models** (submitted to *Quantum Science and Technology*).
---

## 1. Quick start

```bash
pip install -r requirements.txt     # Python 3.11-3.13; a CPU build of PyTorch is enough
python pipeline.py check            # installation check + 21 numerical checks of the theory (about 2 min)
python pipeline.py smoke            # one benchmark block with reduced settings (about 2 min)
python pipeline.py list             # the stages and their run times
python pipeline.py run all --jobs 2 # the whole study (about 16 h on two CPU cores)
python pipeline.py status           # which results exist
```

Single stages can be run on their own, e.g. `python pipeline.py run external`.
The `external` stage is resumable: interrupt it at any time and run it again.

| Stage | What it does 
|---|---|
| `data` | French altitude strata; download and weekly aggregation of the external series 
| `tests` | simulator vs Qiskit (`tests/test_qsim.py`); every theorem checked numerically (`tests/test_theory.py`) 
| `eda` | descriptive analysis, data figure, time-series diagnostics 
| `benchmark` | rolling-origin benchmark, France and Slovenia, 15 models, both protocols 
| `external` | the same benchmark on England and Wales (10 regions) and Chicago 
| `quantum` | spectra, rank, expressibility, gradients, realizability, shots, depolarizing noise, ablations, device-calibrated noise 
| `analysis` | Diebold-Mariano/Holm, block bootstrap, equivalence, calibration, bootstrap curves, specificity search, interactions, excess mortality 
| `sensitivity` | node-based training (exactness check, cost), smoothing-parameter uncertainty, AR(2)/AR(3) working residuals, hybrid forecasts with gradient-boosted trees, planted season x temperature interactions, input-dependent errors 
| `figures` | all figures (vector PDF + PNG) 
| `tables` | summary tables in LaTeX, written to `results/tables/` 

## 2. Folder layout

```
pipeline.py          single entry point (see above)
config.yaml          reference list of every setting (grids, seeds, epochs, block lengths, replicates); not read by the code
requirements.txt
src/
  qsim.py            exact, differentiable state-vector and density-matrix simulator (PyTorch, complex128)
  models.py          VQ-GAM / sVQ-GAM, Fourier-GAM and P-spline GAM (shared NB likelihood, AR(1) working residual,
                     sum-to-zero centring, exact roughness penalty); naive VQ-GAM (light-cone closed form)
  interact.py        bivariate (season x temperature) smoothers: circuit, full and rank-2 tensor Fourier twins
  baselines.py       NB-GLM (Serfling), pyGAM, ARIMAX-DHR, LightGBM, SVR, LSTM, QNN, quantum kernel ridge regression
  metrics.py         MAE, RMSE, R2, Spearman, MAPE, MASE, CRPS, interval score, randomized PIT
  data.py            datasets, information sets of the two forecasting protocols, rolling-origin splits
  analysis.py        reload fitted models, partial effects, exact spectra, shot and noise evaluation
  style.py           plotting defaults (validated colour palette)
scripts/             scripts called by pipeline.py (each can be run on its own)
tests/               test_qsim.py (simulator vs Qiskit), test_theory.py (theorems and propositions)
data/raw/            source extracts for France; data/raw/external is created by the `data` stage
data/processed/      analysis series; data/processed/external is created by the `data` stage;
                     SHA-256 checksums in data/SHA256SUMS*.txt
results/             every intermediate CSV/JSON/pickle; results/external for the external validation, results/tables for the LaTeX tables
figures/             all figures; figures/circuits holds the quantikz/TikZ sources of the circuit diagrams
```

## 3. Models

* **VQ-GAM** (model class) and **sVQ-GAM** (its spectrally regularized estimator, used for all main results):
  one data re-uploading circuit per covariate (N = 3 qubits, L = 2 uploads, K = NL = 6, 30 parameters), negative
  binomial likelihood with log-population offset, sum-to-zero centring, AR(1) term on the log-scale working
  residual, exact roughness penalty from 2K+1 = 13 circuit evaluations, smoothing parameter by forward validation,
  Adam (700 epochs), five-initialization ensemble. The unpenalized VQ-GAM is the same model with lambda = 0.
* **Fourier-GAM** and **P-spline GAM**: classical twins that share everything except the smoother basis.
* Comparators: Serfling NB-GLM, Gaussian GAM (pyGAM), ARIMAX-DHR, LightGBM, SVR, LSTM, QNN, quantum kernel ridge
  regression, naive VQ-GAM, persistence, seasonal naive.

## 4. Forecasting protocols

Forecasts for period t are issued at the end of period t-1.

| Input | operational | conditional |
|---|---|---|
| week/month-of-year angle, trend, containment indicator | calendar (known) | calendar (known) |
| mean temperature, current | week t-1 | week t (observed) |
| mean temperature, lagged | mean of weeks t-2..t-4 | mean of weeks t-1..t-3 |
| PM2.5 (France); PM10 and ozone (Chicago) | week t-1 | week t (observed) |
| Lyme: 2-m temperature, precipitation | month m-1 | month m (observed) |
| COVID-19 deaths (France; 3-week mean, per 10^5) | ending t-1 | ending t-1 |
| outcome | t-1 | t-1 |

## 5. Data provenance

| Source | Content | Access |
|---|---|---|
| Eurostat `demo_r_mwk3_ts`, `demo_r_pjangrp3` | weekly deaths and population, French NUTS-3 | public |
| Météo-France `BASE/QUOT` | daily station temperature | public (data.gouv.fr) |
| CAMS European air-quality reanalysis | PM2.5 | public (Atmosphere Data Store) |
| Our World in Data | COVID-19 deaths, P-scores | public (GitHub `owid/covid-19-data`) |
| Slovenian surveillance system + ERA5 | monthly Lyme borreliosis, temperature, precipitation | **restricted** (data-use agreement) |
| `regEngWales.csv` (Gasparrini et al., Stat. Med. 2012) | daily deaths and weather, 10 regions of England and Wales, 1993-2006 | public, github.com/gasparrini/2012_gasparrini_StatMed_Rcodedata |
| `chicagoNMMAPS` (R package dlnm; NMMAPS) | daily deaths, temperature, PM10, ozone, Chicago, 1987-2000 | public, github.com/cran/dlnm |

The Slovenian series are restricted and are not part of the public repository. Researchers who obtain them from the
data custodian can place the two files in `data/raw/slovenia/` under the names in `data/SHA256SUMS.txt` and verify
them with `cd data && sha256sum -c SHA256SUMS.txt`. Expected format (one row per month, comma-separated):

| File | Columns used |
|---|---|
| `Slovenska_Bistrica_lyme_climate_merged.csv` | `year`, `month`, `cases` (notified Lyme borreliosis, ICD-10 A69.2), `t2m_mean` (ERA5 monthly mean 2-m temperature, degrees C), `precip_total` (ERA5 monthly total precipitation) |
| `_podravje_standardised.csv` | `year`, `month`, `cases`, `t2m_mean`, `precip_total` (daily mean precipitation); other columns are ignored |

Without these files, the French and external analyses can be run on their own (for example
`python scripts/benchmark.py operational low mid high`); the Slovenian datasets require the two files.

The England and Wales and Chicago files are not redistributed here. The `data` stage downloads them from the
sources above and builds the weekly series; `cd data && sha256sum -c SHA256SUMS_external.txt` confirms that the
downloaded and rebuilt files are identical to those used for the reported results.

## 6. Licences and attributions

* Weekly deaths and population: source Eurostat (`demo_r_mwk3_ts`, `demo_r_pjangrp3`), CC BY 4.0. The series were
  aggregated by altitude stratum; Eurostat bears no responsibility for these derived data.
* Temperature: source Météo-France, distributed through data.gouv.fr under the Licence Ouverte / Open Licence 2.0
  (Etalab); daily station values were averaged by week and NUTS-3 region.
* PM2.5: contains modified Copernicus Atmosphere Monitoring Service information (2018-2023). Neither the European
  Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.
* COVID-19 deaths: Our World in Data (`owid/covid-19-data`), CC BY 4.0.
=======
# QGAM_sVQGAM_QST
>>>>>>> 1911a00152636e582a8a858ca15ee997224e1c86
