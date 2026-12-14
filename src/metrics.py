"""Point, rank, probabilistic and comparative forecast metrics."""
import numpy as np
from scipy import stats


def point_metrics(y, yhat, scale=None, mape=True):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = y - yhat
    out = {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
           "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
           "Spearman": stats.spearmanr(y, yhat).statistic if np.std(yhat) > 0 else np.nan,
           "Bias": np.mean(yhat - y)}
    if mape:
        out["MAPE"] = 100 * np.mean(np.abs(e) / np.abs(y))
    if scale is not None:
        out["MASE"] = out["MAE"] / scale
    return out


def crps_samples(y, S):
    """CRPS from predictive samples S (n_obs, n_samples): E|X-y| - 0.5 E|X-X'|."""
    S = np.sort(S, axis=1)
    m = S.shape[1]
    t1 = np.mean(np.abs(S - y[:, None]), 1)
    i = np.arange(1, m + 1)
    t2 = np.sum((2 * i - m - 1) * S, 1) / (m * m)            # = 0.5 E|X-X'|
    return t1 - t2


def crps_gaussian(y, mu, sd):
    z = (y - mu) / sd
    return sd * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def interval_metrics(y, lo, hi, alpha=0.05):
    cov = np.mean((y >= lo) & (y <= hi))
    width = np.mean(hi - lo)
    score = np.mean((hi - lo) + 2 / alpha * (lo - y) * (y < lo) + 2 / alpha * (y - hi) * (y > hi))
    return {"Cov95": cov, "Width95": width, "IS95": score}


def diebold_mariano(e1, e2, h=1, power=2):
    """Harvey-Leybourne-Newbold corrected DM test. Negative statistic: model 1 more accurate."""
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = len(d)
    dbar = d.mean()
    gam = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / n
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(var)
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(np.abs(hln), df=n - 1)
    return hln, p


def nb_samples(mu, alpha, n=2000, rng=None):
    """Draws from NB2(mu, alpha) via the gamma-Poisson mixture. mu: (T,) or (S, T) ensemble."""
    rng = np.random.default_rng(0) if rng is None else rng
    mu = np.atleast_2d(mu)
    alpha = np.atleast_1d(alpha)
    S, T = mu.shape
    k = rng.integers(0, S, size=(T, n))
    m = mu[k, np.arange(T)[:, None]]
    a = alpha[k] if len(alpha) == S else alpha[0]
    lam = rng.gamma(1.0 / a, m * a)
    return rng.poisson(lam).astype(float)
