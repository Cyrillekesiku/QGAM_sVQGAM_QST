"""Helpers to reload fitted additive models and evaluate them."""
import pickle
import math
from pathlib import Path
import numpy as np
import torch

from .models import QuantumBank, FourierBank, PSplineBank, AdditiveNB, fourier_coefficients
from .data import get_dataset
from .qsim import RT, reupload_circuit_noisy, reupload_circuit, z_expect

ROOT = Path(__file__).resolve().parents[1]


def _models_dir(name, protocol):
    from .data import EXTERNAL
    return ROOT / ("results/external" if name in EXTERNAL else "results") / f"models/{protocol}"


def load_vqgam(name, year, protocol="conditional", tag="vqgam"):
    """tag 'vqgam' = sVQ-GAM (penalized); 'vqgam0' = unpenalized VQ-GAM (lambda = 0)."""
    P = pickle.load(open(_models_dir(name, protocol) / f"{tag}_{name}_{year}.pkl", "rb"))
    models = []
    for st in P["states"]:
        bank = QuantumBank(P["p"], P["N"], P["L"])
        m = AdditiveNB(bank, len(P["lmu"]), P["doms"])
        m.load_state_dict(st)
        models.append(m)
    return models, P


def load_pspline(name, year, protocol="conditional"):
    P = pickle.load(open(_models_dir(name, protocol) / f"pspline_{name}_{year}.pkl", "rb"))
    ds = get_dataset(name, protocol)
    bank = PSplineBank(P["p"], P["doms"], P["cyclic"])
    m = AdditiveNB(bank, len(ds["lin"]), P["doms"])
    m.load_state_dict(P["states"][0])
    return m, P


def load_fourier(name, year, protocol="conditional", tag="fourier"):
    P = pickle.load(open(_models_dir(name, protocol) / f"{tag}_{name}_{year}.pkl", "rb"))
    ds = get_dataset(name, protocol)
    bank = FourierBank(P["p"], P["K"])
    m = AdditiveNB(bank, len(ds["lin"]), P["doms"])
    m.load_state_dict(P["states"][0])
    return m, P


@torch.no_grad()
def partial_effect(model, j, grid_enc):
    """Centred partial effect f_j(u) - mean_train f_j on the log scale."""
    Z = torch.zeros(len(grid_enc), model.bank.p, dtype=RT)
    Z[:, j] = torch.tensor(grid_enc, dtype=RT)
    return (model.bank(Z)[:, j] - model.center[j]).numpy()


@torch.no_grad()
def exact_spectrum(model, j):
    K = model.bank.K
    n = 2 * K + 1
    u = 2 * math.pi * torch.arange(n, dtype=RT) / n
    Z = torch.zeros(n, model.bank.p, dtype=RT)
    Z[:, j] = u
    c = fourier_coefficients(model.bank(Z)[:, j:j + 1])[:, 0].numpy()
    om = np.fft.fftfreq(n, 1 / n).round().astype(int)
    pw = np.array([np.abs(c[om == 0]).sum() ** 2 * 0] + [(np.abs(c[om == k]) ** 2).sum() + (np.abs(c[om == -k]) ** 2).sum()
                                                         for k in range(1, K + 1)])
    return np.arange(0, K + 1), pw


# ---------------------------------------------------------------- finite-shot and noisy evaluation of a bank
@torch.no_grad()
def bank_expectations_noisy(bank, Z, p1, p2, readout_err):
    B, p = Z.shape
    out = torch.zeros(B, p, dtype=RT)
    for j in range(p):
        ez = reupload_circuit_noisy(torch.tensor(Z[:, j], dtype=RT), bank.theta[j], bank.N, bank.L,
                                    p1=p1, p2=p2, readout_err=readout_err)
        out[:, j] = ez @ bank.w[j]
    return out


@torch.no_grad()
def bank_expectations_shots(bank, Z, shots, rng):
    """Estimate sum_q w_q <Z_q> from `shots` computational-basis samples per circuit execution."""
    B, p = Z.shape
    N = bank.N
    idx = np.arange(2 ** N)
    signs = np.stack([(1 - 2 * ((idx >> (N - 1 - q)) & 1)) for q in range(N)])          # (N, 2^N)
    out = np.zeros((B, p))
    for j in range(p):
        u = torch.tensor(Z[:, j], dtype=RT)
        th = bank.theta[j].unsqueeze(0).repeat(B, 1, 1, 1)
        psi = reupload_circuit(u, th, N, bank.L)
        probs = (psi.conj() * psi).real.numpy()
        probs = probs / probs.sum(1, keepdims=True)
        counts = np.array([rng.multinomial(shots, pr) for pr in probs]) / shots
        out[:, j] = (counts @ signs.T) @ bank.w[j].numpy()
    return torch.tensor(out)
