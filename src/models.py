"""
The spectrally regularised variational quantum GAM (sVQ-GAM) and its two
classical twins (Fourier-GAM, P-spline GAM), all sharing one likelihood, one
identifiability constraint and one roughness functional, so that the only thing that
differs between them is the function class of the univariate smoothers.

    log mu_t = o_t + b0 + beta^T z_t + sum_j [ f_j(x~_jt) - mean_train f_j ]
    y_t ~ NegBin(mu_t, alpha)          (Var y = mu + alpha mu^2)

    loss = -1/M sum_t log p(y_t | mu_t, alpha) + lambda * sum_j  J[f_j],
    J[f]  = (1/|D|) int_D (f''(u))^2 du        (D = encoding domain of feature j)
"""
import math
import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import BSpline

from .qsim import reupload_circuit, z_expect, original_vqgam_circuit, RT

DELTA = math.pi / 10           # margin of the encoding interval [DELTA, pi - DELTA]


# =============================================================================
# Feature encoding
# =============================================================================
class AngleEncoder:
    """Min-max map of each non-cyclic covariate onto [DELTA, pi-DELTA] (training statistics
    only); cyclic covariates (season) are already angles on [0, 2 pi)."""

    def __init__(self, cyclic):
        self.cyclic = np.asarray(cyclic, bool)

    def fit(self, X):
        self.lo, self.hi = np.nanmin(X, 0), np.nanmax(X, 0)
        return self

    def transform(self, X):
        Z = DELTA + (math.pi - 2 * DELTA) * (X - self.lo) / (self.hi - self.lo + 1e-12)
        Z[:, self.cyclic] = X[:, self.cyclic]
        return Z

    def inverse(self, Z, j):
        if self.cyclic[j]:
            return Z
        return self.lo[j] + (Z - DELTA) * (self.hi[j] - self.lo[j]) / (math.pi - 2 * DELTA)

    def domain(self, j):
        return (0.0, 2 * math.pi) if self.cyclic[j] else (DELTA, math.pi - DELTA)


# =============================================================================
# Exact spectral roughness penalty for band-limited (trigonometric) smoothers
# =============================================================================
def curvature_gram(K, a, b):
    """M[w', w] = w'^2 w^2 (1/(b-a)) int_a^b exp(i (w - w') u) du  for w, w' in fft order."""
    n = 2 * K + 1
    om = np.fft.fftfreq(n, 1.0 / n).round().astype(int)
    d = om[None, :] - om[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        I = np.where(d == 0, 1.0 + 0j,
                     (np.exp(1j * d * b) - np.exp(1j * d * a)) / (1j * d * (b - a)))
    M = (om[:, None] ** 2) * (om[None, :] ** 2) * I
    return torch.tensor(M, dtype=torch.complex128), om


def fourier_coefficients(values):
    """values: (2K+1, p) samples of p band-limited functions at u_k = 2 pi k/(2K+1).
    Returns c (2K+1, p), exact for any trigonometric polynomial of degree <= K."""
    n = values.shape[0]
    return torch.fft.fft(values.to(torch.complex128), dim=0) / n


# =============================================================================
# Smoother banks:  forward(Z: (B, p)) -> (B, p)
# =============================================================================
class QuantumBank(nn.Module):
    """p independent re-uploading PQC smoothers, f_j(u) = sum_q w_jq <Z_q>_{u, theta_j}."""

    def __init__(self, p, N=3, L=2, ent="ring", readout="weighted", seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.p, self.N, self.L, self.ent, self.readout = p, N, L, ent, readout
        self.theta = nn.Parameter(2 * math.pi * torch.rand(p, L + 1, N, 3, generator=g, dtype=RT))
        nw = N if readout == "weighted" else 1
        self.w = nn.Parameter(0.02 * torch.randn(p, nw, generator=g, dtype=RT))
        self.K = N * L

    def expectations(self, Z):
        B = Z.shape[0]
        u = Z.T.reshape(-1)
        th = self.theta.repeat_interleave(B, dim=0)
        ez = z_expect(reupload_circuit(u, th, self.N, self.L, ent=self.ent), self.N)
        return ez.reshape(self.p, B, self.N)

    def forward(self, Z):
        ez = self.expectations(Z)
        if self.readout != "weighted":
            ez = ez[..., :1]
        return torch.einsum("pbn,pn->bp", ez, self.w)

    def n_params(self):
        return self.theta.numel() + self.w.numel()


class FourierBank(nn.Module):
    """Classical twin with the identical frequency support {-K..K}: f_j(u) = sum_k a cos ku + b sin ku."""

    def __init__(self, p, K=6, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.p, self.K = p, K
        self.a = nn.Parameter(0.01 * torch.randn(p, K, generator=g, dtype=RT))
        self.b = nn.Parameter(0.01 * torch.randn(p, K, generator=g, dtype=RT))

    def forward(self, Z):
        k = torch.arange(1, self.K + 1, dtype=RT)
        A = Z[:, :, None] * k
        return (torch.cos(A) * self.a).sum(-1) + (torch.sin(A) * self.b).sum(-1)

    def n_params(self):
        return self.a.numel() + self.b.numel()


def _cardinal_cubic(t):
    t = np.abs(t)
    out = np.zeros_like(t)
    m1 = t < 1
    m2 = (t >= 1) & (t < 2)
    out[m1] = 2 / 3 - t[m1] ** 2 + t[m1] ** 3 / 2
    out[m2] = (2 - t[m2]) ** 3 / 6
    return out


class PSplineBank(nn.Module):
    """Classical P-spline GAM smoothers (cubic B-splines, n_basis per smoother; cyclic
    basis for periodic covariates).  Same roughness functional J[f] evaluated on a fine grid."""

    def __init__(self, p, domains, cyclic, n_basis=12, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.p, self.domains, self.cyclic, self.nb = p, domains, cyclic, n_basis
        self.beta = nn.Parameter(0.01 * torch.randn(p, n_basis, generator=g, dtype=RT))
        self.K = None

    def basis(self, u, j):
        a, b = self.domains[j]
        u = np.asarray(u, float)
        if self.cyclic[j]:
            h = (b - a) / self.nb
            centres = a + h * np.arange(self.nb)
            d = (u[:, None] - centres[None, :]) / h
            d = (d + self.nb / 2) % self.nb - self.nb / 2
            return _cardinal_cubic(d)
        k = 3
        inner = np.linspace(a, b, self.nb - k + 1)
        t = np.r_[[a] * k, inner, [b] * k]
        uc = np.clip(u, a, b)
        Bm = BSpline.design_matrix(uc, t, k).toarray()
        # linear extrapolation outside the training domain
        lo, hi = u < a, u > b
        if lo.any() or hi.any():
            eps = 1e-4 * (b - a)
            Ba, Ba2 = BSpline.design_matrix([a, a + eps], t, k).toarray()
            Bb, Bb2 = BSpline.design_matrix([b - eps, b], t, k).toarray()
            Bm[lo] = Ba + (u[lo, None] - a) * (Ba2 - Ba) / eps
            Bm[hi] = Bb2 + (u[hi, None] - b) * (Bb2 - Bb) / eps
        return Bm

    def forward(self, Z):
        Zn = Z.detach().numpy()
        cols = [torch.tensor(self.basis(Zn[:, j], j), dtype=RT) @ self.beta[j] for j in range(self.p)]
        return torch.stack(cols, 1)

    def n_params(self):
        return self.beta.numel()


# =============================================================================
# Additive negative-binomial model with AR(1) working-residual term
# =============================================================================
class AdditiveNB(nn.Module):
    """
    Structural predictor   s_t = o_t + b0 + beta^T z_t + sum_j [f_j(x~_jt) - fbar_j]
    One-step predictor     eta_t = s_t + phi * (log(y_{t-1} + 1/2) - s_{t-1})      (ar=True)
    Observation model      y_t ~ NB2(exp(eta_t), alpha)
    The AR(1) term on the log-scale working residual plays the role of the corAR1 error
    structure of a GAMM: the smoothers describe the systematic (structural) dependence
    of mortality/incidence on covariates, net of short-term persistence.
    """

    def __init__(self, bank, n_lin, domains, ar=True):
        super().__init__()
        self.bank, self.domains, self.ar = bank, domains, ar
        self.b0 = nn.Parameter(torch.zeros((), dtype=RT))
        self.beta = nn.Parameter(torch.zeros(n_lin, dtype=RT))
        self.log_alpha = nn.Parameter(torch.tensor(-5.0, dtype=RT))
        self.phi_raw = nn.Parameter(torch.tensor(0.5, dtype=RT))
        self.register_buffer("center", torch.zeros(bank.p, dtype=RT))
        self._grams = None

    @property
    def phi(self):
        return 0.98 * torch.tanh(self.phi_raw) if self.ar else torch.zeros((), dtype=RT)

    def components(self, Z, center=True):
        F = self.bank(Z)
        return F - self.center if center else F

    def structural(self, Z, Lx, O, F=None, c=None):
        F = self.bank(Z) if F is None else F
        c = self.center if c is None else c
        return O + self.b0 + Lx @ self.beta + (F - c).sum(1)

    def one_step(self, s, y):
        """eta for rows 1..T-1 given structural s (T,) and observed y (T,)."""
        if not self.ar:
            return s[1:]
        return s[1:] + self.phi * (torch.log(y[:-1] + 0.5) - s[:-1])

    # ---- roughness
    def roughness(self):
        bank = self.bank
        if hasattr(bank, "penalty"):                # composite banks (e.g. bivariate interaction smoothers)
            return bank.penalty()
        p = bank.p
        if bank.K is not None:                      # band-limited: exact via 2K+1 evaluations
            K = bank.K
            n = 2 * K + 1
            u = 2 * math.pi * torch.arange(n, dtype=RT) / n
            vals = bank(u[:, None].repeat(1, p))
            c = fourier_coefficients(vals)
            if self._grams is None:
                self._grams = [curvature_gram(K, *self.domains[j])[0] for j in range(p)]
            return torch.stack([(c[:, j].conj() @ self._grams[j] @ c[:, j]).real for j in range(p)])
        pens = []
        for j in range(p):
            a, b = self.domains[j]
            g = np.linspace(a, b, 201)
            h = g[1] - g[0]
            Bm = torch.tensor(bank.basis(g, j), dtype=RT)
            f = Bm @ bank.beta[j]
            d2 = (f[2:] - 2 * f[1:-1] + f[:-2]) / h ** 2
            pens.append((d2 ** 2).mean())
        return torch.stack(pens)

    @staticmethod
    def nb_nll(y, eta, log_alpha):
        a = torch.exp(log_alpha)
        r = 1.0 / a
        mu = torch.exp(eta)
        ll = (torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1)
              + r * torch.log(r / (r + mu)) + y * torch.log(mu / (r + mu)))
        return -ll


def _t(a):
    return torch.as_tensor(np.asarray(a, float), dtype=RT)


def fit_additive(bank, Ztr, Ltr, Otr, ytr, domains, lam, epochs=700, lr=0.03, ar=True, verbose=False, weights=None,
                 stop_nll=None):
    """Full-batch Adam with cosine decay on a contiguous training block. Returns (model, history).
    `weights` (optional, length M) are case weights of the likelihood terms, used by the
    moving-block bootstrap (bootstrap counts); the structural predictor is always evaluated on the
    original contiguous series so that the AR(1) term keeps its true predecessor.
    `stop_nll` (optional): stop as soon as the training NLL reaches this value (early stopping used only by the
    implicit-bias control of quantum_specificity.py)."""
    Z, Lx, O, y = _t(Ztr), _t(Ltr), _t(Otr), _t(ytr)
    wts = None if weights is None else _t(weights)
    model = AdditiveNB(bank, Lx.shape[1], domains, ar=ar)
    with torch.no_grad():
        model.b0.copy_(torch.log((y / torch.exp(O)).mean()))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 30)
    hist = {"loss": [], "nll": [], "pen": []}
    for ep in range(epochs):
        opt.zero_grad()
        F = model.bank(Z)
        c = F.mean(0)                                   # identifiability: sum_t f_j(x_jt) = 0
        s = model.structural(Z, Lx, O, F=F, c=c)
        if ar:
            eta, yy = model.one_step(s, y), y[1:]
            ww = None if wts is None else wts[1:]
        else:
            eta, yy = s, y
            ww = wts
        ll = model.nb_nll(yy, eta, model.log_alpha)
        nll = ll.mean() if ww is None else (ww * ll).sum() / ww.sum()
        pen = model.roughness().sum() if lam > 0 else torch.zeros((), dtype=RT)
        loss = nll + lam * pen
        if stop_nll is not None and nll.item() <= stop_nll:
            hist["loss"].append(loss.item()); hist["nll"].append(nll.item()); hist["pen"].append(pen.item())
            break
        loss.backward()
        opt.step(); sched.step()
        hist["loss"].append(loss.item()); hist["nll"].append(nll.item()); hist["pen"].append(pen.item())
        if verbose and ep % 100 == 0:
            print(ep, round(loss.item(), 5), round(nll.item(), 5), round(pen.item(), 5))
    with torch.no_grad():
        model.center.copy_(model.bank(Z).mean(0))
    return model, hist


@torch.no_grad()
def predict_additive(model, Z, Lx, O, y=None):
    """If model.ar: inputs must start with ONE conditioning row (the last observed week
    before the forecast window) and y must hold the observed outcomes of all rows (the
    outcome of the final row is not used). Returns mu for rows 1..T-1 (one-step-ahead).
    If not model.ar: returns mu for all rows."""
    s = model.structural(_t(Z), _t(Lx), _t(O))
    if model.ar:
        eta = model.one_step(s, _t(y))
    else:
        eta = s
    return torch.exp(eta).numpy(), float(torch.exp(model.log_alpha))


@torch.no_grad()
def structural_mu(model, Z, Lx, O):
    return torch.exp(model.structural(_t(Z), _t(Lx), _t(O))).numpy()


# =============================================================================
# Linearised effective degrees of freedom (mgcv-style) of a fitted additive model
# =============================================================================
def effective_df(model, Ztr, Ltr, Otr, ytr, lam):
    """EDF_j = tr( (J^T W J + lam S)^-1 J^T W J )_jj-block, J = d eta / d params of smoother j,
    W = NB working weights, S = Hessian of the roughness of smoother j (Gauss-Newton)."""
    params = [p for p in model.bank.parameters()]
    Z = torch.tensor(Ztr, dtype=RT)
    p = model.bank.p
    F = model.bank(Z)                                                     # (B, p)
    mu = torch.exp(torch.tensor(Otr) + model.b0 + torch.tensor(Ltr) @ model.beta
                   + (F - F.mean(0)).sum(1)).detach()
    a = float(torch.exp(model.log_alpha))
    Wt = (mu / (1 + a * mu)).numpy()                                      # NB2 working weights (log link)
    out = []
    for j in range(p):
        rows = []
        for t in range(F.shape[0]):
            g = torch.autograd.grad(F[t, j] - 0, params, retain_graph=True, allow_unused=True)
            rows.append(torch.cat([gg.reshape(-1) if gg is not None else torch.zeros(pp.numel(), dtype=RT)
                                   for gg, pp in zip(g, params)]).numpy())
        J = np.array(rows)
        J = J - J.mean(0)
        nz = np.abs(J).sum(0) > 0
        J = J[:, nz]
        # roughness Gauss-Newton: J_pen from the 2K+1 / grid evaluation of f_j''
        H = J.T @ (Wt[:, None] * J)
        Spen = _roughness_gn(model, j, nz)
        A = np.linalg.solve(H + lam * len(Wt) * Spen + 1e-9 * np.eye(H.shape[0]), H)
        out.append(float(np.trace(A)))
    return out


def _roughness_gn(model, j, nz):
    params = [p for p in model.bank.parameters()]
    a, b = model.domains[j]
    g = torch.linspace(a, b, 121, dtype=RT)
    h = float(g[1] - g[0])
    Zg = torch.zeros(len(g), model.bank.p, dtype=RT)
    Zg[:, j] = g
    f = model.bank(Zg)[:, j]
    d2 = (f[2:] - 2 * f[1:-1] + f[:-2]) / h ** 2
    rows = []
    for t in range(len(d2)):
        gr = torch.autograd.grad(d2[t], params, retain_graph=True, allow_unused=True)
        rows.append(torch.cat([gg.reshape(-1) if gg is not None else torch.zeros(pp.numel(), dtype=RT)
                               for gg, pp in zip(gr, params)]).numpy())
    Jd = np.array(rows)[:, nz]
    return Jd.T @ Jd / len(d2)


# =============================================================================
# Naive VQ-GAM: the shallow one-circuit-per-covariate construction (closed form via the backward light cone)
# =============================================================================
class OriginalVQGAM:
    """b + sum_i f_i(x~_i), f_i = <Z_0> of the R_y/CNOT-chain circuit (N=4, L=1),
    fixed output map (s + p + 1) / (2(p + 1)) onto the min-max scaled target, COBYLA."""

    def __init__(self, p, N=4, L=1, maxiter=160, rhobeg=0.3, seed=42):
        self.p, self.N, self.L, self.maxiter, self.rhobeg, self.seed = p, N, L, maxiter, rhobeg, seed
        self.nv = N * (L + 1)

    def _raw(self, Z, theta):
        """Uses the exact light-cone closed form of <Z_0> (tests/test_qsim.py verifies it
        against Qiskit to 1e-8):  cos t_{2,0} cos(x + t_{1,0}) - sin t_{2,0} sin(x + t_{1,0}) sin(x + t_{1,1})."""
        s = np.full(Z.shape[0], theta[0])
        for i in range(self.p):
            t = theta[1 + i * self.nv: 1 + (i + 1) * self.nv]
            x = Z[:, i]
            s = s + np.cos(t[4]) * np.cos(x + t[0]) - np.sin(t[4]) * np.sin(x + t[0]) * np.sin(x + t[1])
        return (s + self.p + 1) / (2 * (self.p + 1))

    def fit(self, X, y):
        from scipy.optimize import minimize
        self.lo, self.hi = X.min(0), X.max(0)
        Z = math.pi * (X - self.lo) / (self.hi - self.lo)
        self.ylo, self.yhi = y.min(), y.max()
        ys = (y - self.ylo) / (self.yhi - self.ylo)
        rng = np.random.default_rng(self.seed)
        th0 = rng.uniform(-math.pi / 4, math.pi / 4, 1 + self.p * self.nv)
        self.losses = []

        def obj(t):
            l = float(np.mean((self._raw(Z, t) - ys) ** 2))
            self.losses.append(l)
            return l
        res = minimize(obj, th0, method="COBYLA", options={"maxiter": self.maxiter, "rhobeg": self.rhobeg})
        self.theta = res.x
        self.nfev = res.nfev
        return self

    def predict(self, X):
        Z = math.pi * (X - self.lo) / (self.hi - self.lo)
        return np.maximum(self.ylo + self._raw(Z, self.theta) * (self.yhi - self.ylo), 0)
