"""Classical and quantum comparison models (one-step-ahead forecasting).

Every baseline receives exactly the same information set as the additive models
(season, current and lagged temperature / precipitation, PM2.5, the lagged outcome,
the COVID-19 covariate and a linear trend) and returns a predictive mean and a
predictive standard deviation on the outcome scale (rate per 100 000 for mortality,
cases per month for Lyme borreliosis).
"""
import math
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .qsim import monolithic_vqc, zz_feature_state, RT

warnings.filterwarnings("ignore")


def _std(Xtr, *Xs):
    m, s = Xtr.mean(0), Xtr.std(0) + 1e-12
    return [(Xtr - m) / s] + [(X - m) / s for X in Xs]


def season_harmonics(angle, K=2):
    return np.column_stack([f(k * angle) for k in range(1, K + 1) for f in (np.sin, np.cos)])


def flat_features(Z, Lx, cyclic):
    """Replace the cyclic angle by sin/cos pairs (for models without a periodic basis)."""
    cols = []
    for j in range(Z.shape[1]):
        if cyclic[j]:
            cols += [np.sin(Z[:, j]), np.cos(Z[:, j])]
        else:
            cols.append(Z[:, j])
    return np.column_stack(cols + [Lx])


def to_outcome(eta_like, pop, kind):
    """log-rate scale -> outcome scale."""
    return np.exp(eta_like) if kind == "lyme_log1p" else np.exp(eta_like)


# ----------------------------------------------------------------------------- NB-GLM (Serfling)
def nb_glm(Ztr, Ltr, Otr, ytr, Zte, Lte, Ote, cyclic, extra_quadratic=1):
    import statsmodels.api as sm

    def X(Z, Lx):
        cols = []
        for j in range(Z.shape[1]):
            if cyclic[j]:
                cols.append(season_harmonics(Z[:, j], 2))
            else:
                cols.append(Z[:, [j]])
                if j == extra_quadratic:
                    cols.append(Z[:, [j]] ** 2)
        return np.column_stack(cols + [Lx])
    Xtr, Xte = X(Ztr, Ltr), X(Zte, Lte)
    keep = Xtr.std(0) > 0
    m, s = Xtr[:, keep].mean(0), Xtr[:, keep].std(0)
    A = sm.add_constant((Xtr[:, keep] - m) / s)
    B = sm.add_constant((Xte[:, keep] - m) / s, has_constant="add")
    res = sm.NegativeBinomial(ytr, A, offset=Otr).fit(disp=0, maxiter=500)
    alpha = res.params[-1]
    beta = res.params[:-1]
    mu = np.exp(B @ beta + Ote)
    return mu, alpha


# ----------------------------------------------------------------------------- pyGAM (Gaussian GAM on the log outcome)
def pygam_gaussian(Ztr, Ltr, ytr_rate, Zte, Lte, cyclic):
    from pygam import LinearGAM, s, l
    terms = None
    for j in range(Ztr.shape[1]):
        t = s(j, n_splines=12, basis="cp" if cyclic[j] else "ps")
        terms = t if terms is None else terms + t
    for k in range(Ltr.shape[1]):
        if Ltr[:, k].std() > 0:
            terms = terms + l(Ztr.shape[1] + k)
    Xtr, Xte = np.column_stack([Ztr, Ltr]), np.column_stack([Zte, Lte])
    gam = LinearGAM(terms).gridsearch(Xtr, ytr_rate, lam=np.logspace(-3, 3, 13), progress=False)
    resid_sd = np.std(ytr_rate - gam.predict(Xtr))
    return gam.predict(Xte), np.full(len(Xte), resid_sd)


# ----------------------------------------------------------------------------- dynamic harmonic regression
def arimax(ytr_t, Xtr, yte_t, Xte, order=(1, 0, 1)):
    """ARIMA errors + exogenous regressors on a transformed outcome; one-step-ahead
    predictions over the test window with parameters frozen at their training values."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    keep = Xtr.std(0) > 0
    m, s = Xtr[:, keep].mean(0), Xtr[:, keep].std(0)
    A, B = (Xtr[:, keep] - m) / s, (Xte[:, keep] - m) / s
    mod = SARIMAX(ytr_t, exog=A, order=order, trend="c")
    res = mod.fit(disp=0, maxiter=500)
    full = res.append(yte_t, exog=B, refit=False)
    pr = full.get_prediction(start=len(ytr_t), end=len(ytr_t) + len(yte_t) - 1)
    return pr.predicted_mean, np.sqrt(pr.var_pred_mean)


# ----------------------------------------------------------------------------- gradient boosting
def lgbm(Xtr, ytr, Xte, seeds=(0, 1, 2, 3, 4)):
    import lightgbm as lgb
    P, R = [], []
    for sd in seeds:
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=7, min_child_samples=8,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=sd, verbose=-1)
        m.fit(Xtr, ytr)
        P.append(m.predict(Xte)); R.append(ytr - m.predict(Xtr))
    P = np.array(P)
    sd = np.sqrt(np.var(np.concatenate(R)) + P.var(0))
    return P.mean(0), sd


# ----------------------------------------------------------------------------- SVR
def svr(Xtr, ytr, Xte, nval):
    from sklearn.svm import SVR
    Xs, Xt = _std(Xtr, Xte)
    ym, ys = ytr.mean(), ytr.std()
    yz = (ytr - ym) / ys
    best = (np.inf, None)
    for C in [0.3, 1, 3, 10, 30]:
        for g in [0.01, 0.03, 0.1, 0.3]:
            for eps in [0.05, 0.1]:
                m = SVR(C=C, gamma=g, epsilon=eps).fit(Xs[:-nval], yz[:-nval])
                v = np.mean((m.predict(Xs[-nval:]) - yz[-nval:]) ** 2)
                if v < best[0]:
                    best = (v, (C, g, eps))
    C, g, eps = best[1]
    m = SVR(C=C, gamma=g, epsilon=eps).fit(Xs, yz)
    sd = np.std(yz - m.predict(Xs)) * ys
    return m.predict(Xt) * ys + ym, np.full(len(Xt), sd)


# ----------------------------------------------------------------------------- LSTM
class _LSTM(nn.Module):
    def __init__(self, d, h=32):
        super().__init__()
        self.lstm = nn.LSTM(d, h, batch_first=True)
        self.head = nn.Linear(h, 1)

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.head(o[:, -1]).squeeze(-1)


def lstm(F_all, y_all, n_tr, window=8, seeds=(0, 1, 2, 3, 4), nval=26, epochs=400):
    """F_all: (T, d) exogenous features for the whole series (train+test), y_all: outcome.
    Sequences use outcome lags y_{t-window..t-1} and features up to t."""
    T = len(y_all)
    ym, ys = y_all[:n_tr].mean(), y_all[:n_tr].std()
    Fm, Fs = F_all[:n_tr].mean(0), F_all[:n_tr].std(0) + 1e-12
    yz = (y_all - ym) / ys
    Fz = (F_all - Fm) / Fs
    ylag = np.r_[np.nan, yz[:-1]]
    inp = np.column_stack([ylag, Fz])
    idx = np.arange(window, T)
    X = np.stack([inp[i - window + 1:i + 1] for i in idx])
    Y = yz[idx]
    tr = idx < n_tr
    Xtr, Ytr, Xte = torch.tensor(X[tr], dtype=torch.float32), torch.tensor(Y[tr], dtype=torch.float32), torch.tensor(X[~tr], dtype=torch.float32)
    preds, res = [], []
    for sd in seeds:
        torch.manual_seed(sd)
        net = _LSTM(X.shape[2])
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        best, state, bad = np.inf, None, 0
        for ep in range(epochs):
            net.train(); opt.zero_grad()
            loss = ((net(Xtr[:-nval]) - Ytr[:-nval]) ** 2).mean()
            loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                v = ((net(Xtr[-nval:]) - Ytr[-nval:]) ** 2).mean().item()
            if v < best - 1e-5:
                best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad > 40:
                    break
        net.load_state_dict(state)
        with torch.no_grad():
            preds.append(net(Xte).numpy()); res.append((net(Xtr) - Ytr).numpy())
    P = np.array(preds)
    sd = np.sqrt(np.var(np.concatenate(res)) + P.var(0)) * ys
    return P.mean(0) * ys + ym, sd


# ----------------------------------------------------------------------------- QNN: monolithic re-uploading VQC
def qnn(Ztr, ytr_t, Zte, L=3, seeds=(0, 1, 2), epochs=500, lr=0.03, nval=26):
    """Z: angle-encoded inputs (one qubit per covariate); target: transformed outcome,
    standardised. Readout sum_q w_q <Z_q> + b, squared loss, Adam, early stopping."""
    N = Ztr.shape[1]
    ym, ys = ytr_t.mean(), ytr_t.std()
    yz = torch.tensor((ytr_t - ym) / ys, dtype=RT)
    Ztr_t, Zte_t = torch.tensor(Ztr, dtype=RT), torch.tensor(Zte, dtype=RT)
    preds, res = [], []
    for sd in seeds:
        g = torch.Generator().manual_seed(sd)
        th = nn.Parameter(2 * math.pi * torch.rand(L + 1, N, 3, generator=g, dtype=RT))
        w = nn.Parameter(0.1 * torch.randn(N, generator=g, dtype=RT))
        b = nn.Parameter(torch.zeros((), dtype=RT))
        opt = torch.optim.Adam([th, w, b], lr=lr)
        best, state = np.inf, None
        for ep in range(epochs):
            opt.zero_grad()
            out = monolithic_vqc(Ztr_t[:-nval], th, N, L) @ w + b
            loss = ((out - yz[:-nval]) ** 2).mean()
            loss.backward(); opt.step()
            if ep % 10 == 0 or ep == epochs - 1:
                with torch.no_grad():
                    v = ((monolithic_vqc(Ztr_t[-nval:], th, N, L) @ w + b - yz[-nval:]) ** 2).mean().item()
                if v < best:
                    best, state = v, (th.detach().clone(), w.detach().clone(), b.detach().clone())
        th0, w0, b0 = state
        with torch.no_grad():
            preds.append((monolithic_vqc(Zte_t, th0, N, L) @ w0 + b0).numpy())
            res.append((monolithic_vqc(Ztr_t, th0, N, L) @ w0 + b0 - yz).numpy())
    P = np.array(preds)
    sd = np.sqrt(np.var(np.concatenate(res)) + P.var(0)) * ys
    return P.mean(0) * ys + ym, sd, N * (L + 1) * 3 + N + 1


# ----------------------------------------------------------------------------- quantum kernel ridge regression
def qkrr(Ztr, ytr_t, Zte, nval=26):
    ym, ys = ytr_t.mean(), ytr_t.std()
    yz = (ytr_t - ym) / ys
    best = (np.inf, None)
    cache = {}
    for gam in [0.1, 0.2, 0.4, 0.8]:
        Ptr = zz_feature_state(torch.tensor(Ztr, dtype=RT), reps=2, gamma=gam)
        Pte = zz_feature_state(torch.tensor(Zte, dtype=RT), reps=2, gamma=gam)
        Ktr = (Ptr.conj() @ Ptr.T).abs().numpy() ** 2
        Kte = (Pte.conj() @ Ptr.T).abs().numpy() ** 2
        cache[gam] = (Ktr, Kte)
        n = len(yz) - nval
        for a in [1e-3, 1e-2, 1e-1, 1.0]:
            c = np.linalg.solve(Ktr[:n, :n] + a * np.eye(n), yz[:n])
            v = np.mean((Ktr[n:, :n] @ c - yz[n:]) ** 2)
            if v < best[0]:
                best = (v, (gam, a))
    gam, a = best[1]
    Ktr, Kte = cache[gam]
    c = np.linalg.solve(Ktr + a * np.eye(len(yz)), yz)
    sd = np.std(yz - Ktr @ c) * ys
    return Kte @ c * ys + ym, np.full(len(Zte), sd), best[1]
