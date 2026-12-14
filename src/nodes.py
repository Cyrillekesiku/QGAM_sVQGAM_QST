"""
Node-based evaluation and training of re-uploading smoothers.

By theorem 1, every smoother f_j of the sVQ-GAM is a trigonometric polynomial of degree K = NL in its encoded
input.  It is therefore determined exactly by its values at the 2K+1 equispaced nodes u_k = 2 pi k / (2K+1):

    f_j(u) = sum_k f_j(u_k) D(u - u_k),    D(v) = (1/(2K+1)) sum_{|w| <= K} exp(i w v)       (trigonometric interpolation)

so the likelihood, the centring constants, the exact penalty and the forecasts can all be computed from the same
2K+1 circuit evaluations per smoother.  Gradients follow by the chain rule from the parameter-shift derivatives at
the nodes.  Node-based training computes the same objective and the same gradients as direct training (up to
floating-point rounding), but the number of circuit evaluations per epoch no longer grows with the length of the
series:  p (2K+1) (1 + 2 n_theta) instead of p (M + 2K+1) (1 + 2 n_theta).
"""
import math
import torch
import torch.nn as nn

from .models import QuantumBank, fourier_coefficients
from .qsim import RT


def interpolation_matrix(Z, K):
    """(B, 2K+1) matrix of cardinal functions D(u - u_k) for every column of the inputs; real."""
    n = 2 * K + 1
    uk = 2 * math.pi * torch.arange(n, dtype=RT) / n
    v = Z[..., None] - uk                                   # (B, p, n)
    w = torch.arange(1, K + 1, dtype=RT)
    return (1.0 + 2.0 * torch.cos(v[..., None] * w).sum(-1)) / n


class NodeQuantumBank(nn.Module):
    """Same parameters and function class as QuantumBank, evaluated through its 2K+1 node values.
    `n_circuit_calls` counts the circuit evaluations requested by forward passes (excluding parameter shifts)."""

    def __init__(self, p, N=3, L=2, ent="ring", readout="weighted", seed=0):
        super().__init__()
        self.inner = QuantumBank(p, N, L, ent=ent, readout=readout, seed=seed)
        self.p, self.N, self.L, self.K = p, N, L, N * L
        self.n_circuit_calls = 0

    @property
    def theta(self):
        return self.inner.theta

    @property
    def w(self):
        return self.inner.w

    def node_values(self):
        # the node values are shared by the likelihood, the centring and the penalty of one optimization step:
        # they are recomputed only when a parameter has changed (torch increments _version on in-place updates)
        key = (torch.is_grad_enabled(),) + tuple((q._version, float(q.detach().sum())) for q in self.inner.parameters())
        if getattr(self, "_key", None) == key:
            return self._V
        n = 2 * self.K + 1
        u = 2 * math.pi * torch.arange(n, dtype=RT) / n
        self.n_circuit_calls += n * self.p
        self._V = self.inner(u[:, None].repeat(1, self.p))     # (2K+1, p)
        self._key = key
        return self._V

    def forward(self, Z):
        V = self.node_values()
        D = interpolation_matrix(Z, self.K)                   # (B, p, n)
        return torch.einsum("bpn,np->bp", D, V)

    def coefficients(self):
        return fourier_coefficients(self.node_values())

    def n_params(self):
        return self.inner.n_params()

    def state_for_direct(self):
        """State dict loadable into a QuantumBank of the same shape."""
        return self.inner.state_dict()


class NodeInteractionBank(nn.Module):
    """InteractionBank evaluated through its node values: the bivariate smoother is a trigonometric polynomial of
    degree K in each variable, hence determined by its (2K+1)^2 values on the product grid of nodes, which are also
    the evaluations used by the exact thin-plate penalty.  Same parameters, objective and gradients as the direct
    InteractionBank (2-D interpolation with the product Dirichlet kernel)."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.K, self.p, self.domains = inner.K, inner.p, inner.domains

    def grid_values(self):
        key = (torch.is_grad_enabled(),) + tuple((q._version, float(q.detach().sum())) for q in self.inner.parameters())
        if getattr(self, "_key", None) == key:
            return self._V
        n = 2 * self.K + 1
        u = 2 * math.pi * torch.arange(n, dtype=RT) / n
        U1, U2 = torch.meshgrid(u, u, indexing="ij")
        self._V = self.inner.bi(U1.reshape(-1), U2.reshape(-1)).reshape(n, n)
        self._key = key
        return self._V

    def forward(self, Z):
        V = self.grid_values()
        D1 = interpolation_matrix(Z[:, 0:1], self.K)[:, 0]           # (B, n)
        D2 = interpolation_matrix(Z[:, 1:2], self.K)[:, 0]
        f2 = torch.einsum("bk,kl,bl->b", D1, V, D2)[:, None]
        if self.inner.main is None:
            return f2
        return torch.cat([f2, self.inner.main(Z[:, 2:])], 1)

    def penalty(self):
        n = 2 * self.K + 1
        V = self.grid_values()
        C = torch.fft.fft2(V.to(torch.complex128)) / n ** 2
        c = C.reshape(-1)
        pens = [(c.conj() @ self.inner._M2 @ c).real]
        if self.inner.main is not None:
            u = 2 * math.pi * torch.arange(n, dtype=RT) / n
            vals = self.inner.main(u[:, None].repeat(1, self.inner.main.p))
            c1 = fourier_coefficients(vals)
            pens += [(c1[:, j].conj() @ self.inner._M1[j] @ c1[:, j]).real for j in range(self.inner.main.p)]
        return torch.stack(pens)

    def n_params(self):
        return self.inner.n_params()
