"""
Bivariate (interaction) smoothers for the VQ-GAM and their classical twins.

A bivariate smoother f(u1, u2) replaces the two main-effect smoothers of season (u1, periodic) and temperature
(u2) by one function of both.  Three parametrizations of the same band-limited space T_K x T_K are compared:

* QuantumBivariate:   N-qubit re-uploading circuit alternating encodings of u1 and u2,
                       W_0 S(u1) W_1 S(u2) W_2 ... S(u2) W_{2L}, S(u) = R_y(u)^{(x)N}; weighted Z readout.
                       Its spectrum lies in {|w1| <= NL} x {|w2| <= NL} (same argument as Theorem 1, applied to each
                       variable), and its 3N(2L+1) + N parameters span a low-dimensional manifold of that space.
* TensorFourier:      f = phi(u1)^T A phi(u2) with the full (2K+1)^2 real coefficient matrix A.
* LowRankFourier:     f = sum_r (phi(u1).a_r)(phi(u2).b_r), rank R chosen to match the quantum parameter count.

The roughness of every bivariate smoother is the thin-plate functional
    J[f] = (1/|D1||D2|) int int (f_11^2 + 2 f_12^2 + f_22^2) du1 du2 ,
computed exactly from (2K+1)^2 evaluations on a product grid (2-D DFT, no aliasing) as c^H M c with
    M = A1 (x) G2 + 2 B1 (x) B2 + G1 (x) A2 ,
G_d[w', w] = (1/|D_d|) int_{D_d} exp(i (w - w') u) du,  B_d = w' w G_d,  A_d = w'^2 w^2 G_d.
Main-effect smoothers of the remaining covariates are the usual univariate banks.
"""
import math
import numpy as np
import torch
import torch.nn as nn

from src.qsim import zero_state, apply_1q, apply_cnot, ry_mat, rot_mat, ring_pairs, z_expect, RT
from src.models import QuantumBank, FourierBank, curvature_gram, fourier_coefficients


def _gram(K, a, b, power):
    n = 2 * K + 1
    om = np.fft.fftfreq(n, 1.0 / n).round().astype(int)
    d = om[None, :] - om[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        G = np.where(d == 0, 1.0 + 0j, (np.exp(1j * d * b) - np.exp(1j * d * a)) / (1j * d * (b - a)))
    w = (om[:, None] * om[None, :]).astype(float) ** power
    return w * G


def thin_plate_gram(K, dom1, dom2):
    G1, B1, A1 = (_gram(K, *dom1, p) for p in (0, 1, 2))
    G2, B2, A2 = (_gram(K, *dom2, p) for p in (0, 1, 2))
    M = np.kron(A1, G2) + 2 * np.kron(B1, B2) + np.kron(G1, A2)
    return torch.tensor(M, dtype=torch.complex128)


def fourier_features(u, K):
    k = torch.arange(1, K + 1, dtype=RT)
    A = u[:, None] * k
    return torch.cat([torch.ones(len(u), 1, dtype=RT), torch.cos(A), torch.sin(A)], 1)       # (B, 2K+1)


# ----------------------------------------------------------------------------- bivariate parametrizations
class QuantumBivariate(nn.Module):
    def __init__(self, N=3, L=2, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.N, self.L, self.K = N, L, N * L
        self.theta = nn.Parameter(2 * math.pi * torch.rand(2 * L + 1, N, 3, generator=g, dtype=RT))
        self.w = nn.Parameter(0.02 * torch.randn(N, generator=g, dtype=RT))

    def forward(self, u1, u2):
        N, B = self.N, u1.shape[0]
        psi = zero_state(B, N)
        S1, S2 = ry_mat(u1), ry_mat(u2)
        pairs = ring_pairs(N, "ring")
        for l in range(2 * self.L + 1):
            if l > 0:
                S = S1 if l % 2 == 1 else S2
                for q in range(N):
                    psi = apply_1q(psi, S, q, N)
            for q in range(N):
                th = self.theta[l, q]
                psi = apply_1q(psi, rot_mat(th[0], th[1], th[2]), q, N)
            for (c, t) in pairs:
                psi = apply_cnot(psi, c, t, N)
        return z_expect(psi, N) @ self.w

    def n_params(self):
        return self.theta.numel() + self.w.numel()


class TensorFourier(nn.Module):
    def __init__(self, K=6, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.K = K
        self.A = nn.Parameter(0.01 * torch.randn(2 * K + 1, 2 * K + 1, generator=g, dtype=RT))

    def forward(self, u1, u2):
        return ((fourier_features(u1, self.K) @ self.A) * fourier_features(u2, self.K)).sum(1)

    def n_params(self):
        return self.A.numel()


class LowRankFourier(nn.Module):
    def __init__(self, K=6, R=2, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.K, self.R = K, R
        self.a = nn.Parameter(0.3 * torch.randn(R, 2 * K + 1, generator=g, dtype=RT))
        self.b = nn.Parameter(0.05 * torch.randn(R, 2 * K + 1, generator=g, dtype=RT))

    def forward(self, u1, u2):
        return ((fourier_features(u1, self.K) @ self.a.T) * (fourier_features(u2, self.K) @ self.b.T)).sum(1)

    def n_params(self):
        return self.a.numel() + self.b.numel()


# ----------------------------------------------------------------------------- mixed bank (interaction + mains)
class InteractionBank(nn.Module):
    """Column 0 (season) and column 1 (temperature) enter one bivariate smoother; columns 2.. enter univariate
    smoothers of the same family.  forward(Z) -> (B, 1 + p_main) like the univariate banks; penalty() returns
    the exact roughness of every component."""

    def __init__(self, kind, p_total, domains, N=3, L=2, R=2, seed=0):
        super().__init__()
        self.kind, self.K = kind, N * L
        self.p = 1 + (p_total - 2)
        self.domains = domains
        if kind == "quantum":
            self.bi = QuantumBivariate(N, L, seed)
            self.main = QuantumBank(p_total - 2, N, L, seed=seed + 1000) if p_total > 2 else None
        elif kind == "tensor":
            self.bi = TensorFourier(self.K, seed)
            self.main = FourierBank(p_total - 2, self.K, seed=seed + 1000) if p_total > 2 else None
        elif kind == "lowrank":
            self.bi = LowRankFourier(self.K, R, seed)
            self.main = FourierBank(p_total - 2, self.K, seed=seed + 1000) if p_total > 2 else None
        else:
            raise ValueError(kind)
        self._M2 = thin_plate_gram(self.K, domains[0], domains[1])
        self._M1 = [curvature_gram(self.K, *domains[j])[0] for j in range(2, p_total)]

    def forward(self, Z):
        f2 = self.bi(Z[:, 0], Z[:, 1])[:, None]
        if self.main is None:
            return f2
        return torch.cat([f2, self.main(Z[:, 2:])], 1)

    def penalty(self):
        n = 2 * self.K + 1
        u = 2 * math.pi * torch.arange(n, dtype=RT) / n
        U1, U2 = torch.meshgrid(u, u, indexing="ij")
        V = self.bi(U1.reshape(-1), U2.reshape(-1)).reshape(n, n)
        C = torch.fft.fft2(V.to(torch.complex128)) / n ** 2               # exact for degree <= K in each variable
        c = C.reshape(-1)
        pens = [(c.conj() @ self._M2 @ c).real]
        if self.main is not None:
            vals = self.main(u[:, None].repeat(1, self.main.p))
            c1 = fourier_coefficients(vals)
            pens += [(c1[:, j].conj() @ self._M1[j] @ c1[:, j]).real for j in range(self.main.p)]
        return torch.stack(pens)

    def n_params(self):
        return self.bi.n_params() + (self.main.n_params() if self.main is not None else 0)
