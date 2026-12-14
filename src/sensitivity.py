"""
Shared helpers for the sensitivity analyses (lambda uncertainty, higher-order dependence, hybrids).

* `Block`        : one rolling-origin block (training window, test year) with the encoded inputs of benchmark.py.
* `fit_arp`      : the sVQ-GAM objective with an autoregressive working-residual term of order r (r = 1 is the
                   main model), trained through the 2K+1 nodes of every smoother (src/nodes.py), which
                   gives the same estimator as direct training (scripts/node_training.py).
* `forecast_arp` : one-step forecasts of a fitted model.
* `score_draws`  : CRPS, coverage, width, PIT and Ljung-Box statistics from predictive draws.
"""
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from .data import get_dataset
from .models import AngleEncoder, AdditiveNB, _t
from .nodes import NodeQuantumBank
from .metrics import crps_samples, nb_samples

N_Q, L_Q, EPOCHS, LAM_EPOCHS = 3, 2, 700, 400


class Block:
    def __init__(self, name, year, protocol):
        ds = get_dataset(name, protocol)
        self.ds, self.name, self.year, self.protocol = ds, name, year, protocol
        self.kind = ds["kind"]
        self.nval = 26 if self.kind == "mort" else 12
        tr, te = ds["split"](ds["df"], year)
        self.Dtr, self.Dte = ds["design"](tr), ds["design"](te)
        self.enc = AngleEncoder(ds["cyclic"]).fit(self.Dtr["Z"])
        self.Ztr, self.Zte = self.enc.transform(self.Dtr["Z"]), self.enc.transform(self.Dte["Z"])
        self.doms = [self.enc.domain(j) for j in range(self.Ztr.shape[1])]
        lmu = self.Dtr["L"].mean(0)
        self.Ltr, self.Lte = self.Dtr["L"] - lmu, self.Dte["L"] - lmu
        self.p = self.Ztr.shape[1]
        self.y_te = self.Dte["rate"]
        self.pop_te = self.Dte["pop"]

    def to_outcome(self, S):
        return 1e5 * S / self.pop_te[:, None] if self.kind == "mort" else S


class AdditiveNBr(AdditiveNB):
    """AdditiveNB with an AR(r) term on the log-scale working residual:
       eta_t = s_t + sum_{k=1..r} phi_k (log(y_{t-k} + 1/2) - s_{t-k})."""

    def __init__(self, bank, n_lin, domains, order=1):
        super().__init__(bank, n_lin, domains, ar=True)
        self.order = order
        self.phi_raw = nn.Parameter(torch.tensor([0.5] + [0.0] * (order - 1), dtype=torch.float64))

    @property
    def phis(self):
        return 0.98 * torch.tanh(self.phi_raw)

    def one_step_r(self, s, y):
        r = torch.log(y + 0.5) - s
        T, k = len(s), self.order
        eta = s[k:].clone()
        for j in range(1, k + 1):
            eta = eta + self.phis[j - 1] * r[k - j:T - j]
        return eta


def fit_arp(Z, Lx, O, y, doms, lam, order=1, seed=0, epochs=EPOCHS, lr=0.03, weights=None):
    Z, Lx, O, y = _t(Z), _t(Lx), _t(O), _t(y)
    bank = NodeQuantumBank(Z.shape[1], N_Q, L_Q, seed=seed)
    m = AdditiveNBr(bank, Lx.shape[1], doms, order=order)
    with torch.no_grad():
        m.b0.copy_(torch.log((y / torch.exp(O)).mean()))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 30)
    for _ in range(epochs):
        opt.zero_grad()
        F = m.bank(Z); c = F.mean(0)
        s = m.structural(Z, Lx, O, F=F, c=c)
        eta = m.one_step_r(s, y)
        nll = m.nb_nll(y[order:], eta, m.log_alpha).mean()
        loss = nll + (lam * m.roughness().sum() if lam > 0 else 0.0)
        loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        m.center.copy_(m.bank(Z).mean(0))
    return m


@torch.no_grad()
def forecast_arp(m, Zc, Lc, Oc, yc):
    """Inputs start with `order` conditioning rows; returns mu for the remaining rows and alpha."""
    s = m.structural(_t(Zc), _t(Lc), _t(Oc))
    return torch.exp(m.one_step_r(s, _t(yc))).numpy(), float(torch.exp(m.log_alpha))


@torch.no_grad()
def insample_arp(m, Z, Lx, O, y):
    """One-step fitted means on the training window (rows order..M-1)."""
    return forecast_arp(m, Z, Lx, O, y)


def cond_rows(B, order):
    """Training rows used to condition the first test forecasts + test rows."""
    k = order
    Zc = np.vstack([B.Ztr[-k:], B.Zte]); Lc = np.vstack([B.Ltr[-k:], B.Lte])
    Oc = np.r_[B.Dtr["O"][-k:], B.Dte["O"]]; yc = np.r_[B.Dtr["y"][-k:], B.Dte["y"]]
    return Zc, Lc, Oc, yc


def validation_scores(B, lam, order=1, seed=0):
    """Per-period one-step NB log score on the last nval training periods (fit on the rest), as benchmark.py."""
    nv = B.nval
    m = fit_arp(B.Ztr[:-nv], B.Ltr[:-nv], B.Dtr["O"][:-nv], B.Dtr["y"][:-nv], B.doms, lam, order, seed,
                epochs=LAM_EPOCHS)
    k = slice(len(B.Dtr["y"]) - nv - order, len(B.Dtr["y"]))
    mu, a = forecast_arp(m, B.Ztr[k], B.Ltr[k], B.Dtr["O"][k], B.Dtr["y"][k])
    yv = torch.tensor(B.Dtr["y"][-nv:])
    return m.nb_nll(yv, torch.log(torch.tensor(mu)), m.log_alpha).detach().numpy()


def score_draws(y, S, rng, weekly):
    S = np.asarray(S, float)
    lo, hi = np.quantile(S, [0.025, 0.975], 1); q25, q75 = np.quantile(S, [0.25, 0.75], 1)
    crps = crps_samples(y, S)
    pit = (S < y[:, None]).mean(1) + rng.uniform(size=len(y)) * (S == y[:, None]).mean(1)
    return dict(crps=crps, mean=S.mean(1), lo95=lo, hi95=hi, lo50=q25, hi50=q75, pit=pit)


def residual_diagnostics(pit, weekly):
    pit = np.clip(np.asarray(pit), 1e-6, 1 - 1e-6)
    z = stats.norm.ppf(pit)
    lags = [4, 8] if weekly else [3, 6]
    lb = acorr_ljungbox(z, lags=lags, return_df=True)
    return dict(LB_p_l1=float(lb.lb_pvalue.iloc[0]), LB_p_l2=float(lb.lb_pvalue.iloc[1]),
                acf1=float(pd.Series(z).autocorr(1)), KS_p=float(stats.kstest(pit, "uniform").pvalue))


def block_bootstrap_ratio(a, b, block, rng, B=5000):
    n = len(a)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n] % n
    r = 100 * (a[idx].mean(1) / b[idx].mean(1) - 1)
    return 100 * (a.mean() / b.mean() - 1), np.percentile(r, [2.5, 97.5]), np.percentile(r, [5, 95])
