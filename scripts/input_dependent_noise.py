"""
Fitted sVQ-GAMs under input-dependent errors (outside the scope of proposition 5).

Proposition 5(ii) covers noise channels that do not depend on the encoded input.  Here the fitted smoothers of the
two cases of the device study (low-altitude mortality 2023 and Slovenska Bistrica 2022, conditional protocol) are
evaluated by exact density-matrix simulation under four input-dependent error models and one input-independent
control:

  over-rotation      every encoding gate R_y(u) is applied as R_y(u + eps u~), u~ = u wrapped to (-pi, pi] (the angle
                     a compiler implements; R_y(u) and R_y(u~) differ by a global phase)     (miscalibrated amplitude)
  dep(u)             single-qubit depolarizing channel after every encoding gate with probability p |u~| / pi,
                     u~ = u wrapped to (-pi, pi]                                      (error grows with rotation angle)
  ZZ(u)              residual ZZ coupling after every encoding layer, exp(-i (z |u~| / pi) / 2 sum_ring Z_a Z_b)
                     (crosstalk whose duration scales with the rotation angle)
  ZZ (fixed)         the same coupling with a fixed angle z                                (input-independent control)
  drift              over-rotation that grows linearly from 0 at the forecast origin to eps at the end of the test year

Each smoother is evaluated directly at every input and from its 2K+1 nodes (trigonometric interpolation), exactly
(infinite shots) and with 4096 shots, and the forecasts are scored raw and after the affine recalibration of the
device study.  The reported numbers are relative to exact evaluation of the same fitted models.  For over-rotation
the errors are compared with the bounds of proposition 5(iii):  sup |f_eps - f| <= pi |eps| K ||f||_inf (direct) and
Lambda_K pi |eps| K ||f||_inf (nodes), where Lambda_K is the Lebesgue constant of trigonometric interpolation at 2K+1
equispaced nodes.

Usage: python scripts/input_dependent_noise.py
Outputs: results/input_noise/input_dependent_noise.csv, results/input_noise/bounds.csv
"""
import sys, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.data import get_dataset
from src.models import AngleEncoder
from src.analysis import load_vqgam
from src.metrics import point_metrics, crps_samples, nb_samples

OUT = ROOT / "results/input_noise"
OUT.mkdir(parents=True, exist_ok=True)
SHOTS = 4096
I2 = np.eye(2, dtype=complex)
X_ = np.array([[0, 1], [1, 0]], complex); Y_ = np.array([[0, -1j], [1j, 0]]); Z_ = np.diag([1.0 + 0j, -1.0])


def kron_at(U, q, N):
    """Embed a (B,2,2) or (2,2) single-qubit operator on qubit q (q = 0 most significant)."""
    ops = [I2] * N
    if U.ndim == 2:
        ops = [U if k == q else I2 for k in range(N)]
        out = ops[0]
        for o in ops[1:]:
            out = np.kron(out, o)
        return out
    B = U.shape[0]
    left, right = np.eye(2 ** q), np.eye(2 ** (N - q - 1))
    return np.einsum("ab,xcd,ef->xacebdf", left, U, right).reshape(B, 2 ** N, 2 ** N)


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(complex)


def rz(t):
    e = np.exp(-0.5j * t)
    return np.array([[e, 0], [0, np.conj(e)]])


def rot(a, b, c):
    return rz(c) @ ry(np.array(b)) @ rz(a)


def cnot(c, t, N):
    d = 2 ** N
    U = np.zeros((d, d))
    for k in range(d):
        bits = [(k >> (N - 1 - q)) & 1 for q in range(N)]
        if bits[c]:
            bits[t] ^= 1
        U[sum(b << (N - 1 - q) for q, b in enumerate(bits)), k] = 1
    return U.astype(complex)


def zz_diag(N):
    idx = np.arange(2 ** N)
    z = np.stack([1 - 2 * ((idx >> (N - 1 - q)) & 1) for q in range(N)])
    pairs = [(q, (q + 1) % N) for q in range(N)] if N > 2 else [(0, 1)]
    return sum(z[a] * z[b] for a, b in pairs).astype(float), z


def wrap(u):
    return (np.asarray(u) + np.pi) % (2 * np.pi) - np.pi


def smoother_values(x, th, w, N, L, noise, level):
    """Exact <sum_q w_q Z_q> of the smoother circuit at inputs x (B,) under the given error model (density matrix)."""
    B, d = len(x), 2 ** N
    rho = np.zeros((B, d, d), complex); rho[:, 0, 0] = 1
    pairs = [(q, (q + 1) % N) for q in range(N)] if N > 2 else [(0, 1)]
    Cent = np.eye(d, dtype=complex)
    for (c, t) in pairs:
        Cent = cnot(c, t, N) @ Cent
    zzd, zq = zz_diag(N)
    ang = np.abs(wrap(x)) / np.pi
    for l in range(L + 1):
        if l > 0:
            xe = x + level * wrap(x) if noise in ("over-rotation", "drift") else x   # pulse amplitude ~ compiled angle in (-pi, pi]
            for q in range(N):
                U = kron_at(ry(xe), q, N)
                rho = U @ rho @ np.conj(np.transpose(U, (0, 2, 1)))
                if noise == "dep(u)":
                    p = (level * ang)[:, None, None]
                    acc = (1 - 3 * p / 4) * rho
                    for P in (X_, Y_, Z_):
                        Pq = kron_at(P, q, N)
                        acc = acc + (p / 4) * (Pq @ rho @ Pq)
                    rho = acc
            if noise in ("ZZ(u)", "ZZ (fixed)"):
                zeta = level * ang if noise == "ZZ(u)" else np.full(B, level)
                ph = np.exp(-0.5j * zeta[:, None] * zzd[None, :])
                rho = ph[:, :, None] * rho * np.conj(ph)[:, None, :]
        Ul = np.eye(d, dtype=complex)
        for q in range(N):
            Ul = kron_at(rot(*th[l, q]), q, N) @ Ul
        Ul = Cent @ Ul
        rho = Ul @ rho @ Ul.conj().T
    probs = np.real(np.einsum("bii->bi", rho)).clip(0, 1)
    return probs, zq.T @ w


def values_with_shots(probs, wz, rng, shots):
    if shots is None:
        return probs @ wz
    probs = probs / probs.sum(1, keepdims=True)
    counts = np.array([rng.multinomial(shots, p) for p in probs]) / shots
    return counts @ wz


def eval_trig(c, u):
    n = len(c)
    om = np.fft.fftfreq(n, 1.0 / n).round().astype(int)
    return np.real(np.exp(1j * np.outer(u, om)) @ c)


def lebesgue_constant(K, n_grid=20001):
    n = 2 * K + 1
    uk = 2 * np.pi * np.arange(n) / n
    u = np.linspace(0, 2 * np.pi, n_grid)
    v = u[:, None] - uk[None]
    D = (1 + 2 * np.cos(v[..., None] * np.arange(1, K + 1)).sum(-1)) / n
    return np.abs(D).sum(1).max()


def case(name, year, rows, brows, rng, protocol="conditional"):
    ds = get_dataset(name, protocol)
    tr, te = ds["split"](ds["df"], year)
    Dtr, Dte = ds["design"](tr), ds["design"](te)
    enc = AngleEncoder(ds["cyclic"]).fit(Dtr["Z"])
    models, P = load_vqgam(name, year, protocol)
    Ztr, Zte = enc.transform(Dtr["Z"]), enc.transform(Dte["Z"])
    Ltr, Lte = Dtr["L"] - P["lmu"], Dte["L"] - P["lmu"]
    Zc, Lc = np.vstack([Ztr[-1:], Zte]), np.vstack([Ltr[-1:], Lte])
    Oc, yc = np.r_[Dtr["O"][-1:], Dte["O"]], np.r_[Dtr["y"][-1:], Dte["y"]]
    y = Dte["rate"]
    conv = (lambda S: 1e5 * S / Dte["pop"][:, None]) if ds["kind"] == "mort" else (lambda S: S)
    N, L, K, p = P["N"], P["L"], P["K"], P["p"]
    n = 2 * K + 1
    nodes = 2 * math.pi * np.arange(n) / n
    Tc = len(Zc)
    Lam = lebesgue_constant(K)

    def forecast(Ftr_list, Fc_list, recal=False):
        mus, als = [], []
        for m, Ftr, Fc in zip(models, Ftr_list, Fc_list):
            c0 = Ftr.mean(0)
            phi = float(m.phi.detach()); a = float(torch.exp(m.log_alpha.detach()))
            if recal:
                X = np.column_stack([Ftr - c0, Ltr]); Xd = X[1:] - phi * X[:-1]
                off = Dtr["O"][1:] + phi * (np.log(Dtr["y"][:-1] + 0.5) - Dtr["O"][:-1])
                A = sm.add_constant(Xd, has_constant="add") * np.r_[1 - phi, np.ones(Xd.shape[1])]
                keep = np.r_[True, Xd.std(0) > 0]
                g = sm.GLM(Dtr["y"][1:], A[:, keep], family=sm.families.NegativeBinomial(alpha=a), offset=off).fit()
                Xc = np.column_stack([Fc - c0, Lc]); Xcd = Xc[1:] - phi * Xc[:-1]
                Bm = (sm.add_constant(Xcd, has_constant="add") * np.r_[1 - phi, np.ones(Xcd.shape[1])])[:, keep]
                eta = Bm @ g.params + Oc[1:] + phi * (np.log(yc[:-1] + 0.5) - Oc[:-1])
            else:
                s = Oc + m.b0.item() + Lc @ m.beta.detach().numpy() + (Fc - c0).sum(1)
                eta = s[1:] + phi * (np.log(yc[:-1] + 0.5) - s[:-1])
            mus.append(np.exp(eta)); als.append(a)
        S = conv(nb_samples(np.array(mus), np.array(als), n=4000, rng=np.random.default_rng(7)))
        return point_metrics(y, S.mean(1), mape=False)["MAE"], crps_samples(y, S).mean()

    def evaluate(noise, level, strategy, shots):
        Ftr_l, Fc_l, err = [], [], 0.0
        for m in models:
            th = m.bank.theta.detach().numpy(); w = m.bank.w.detach().numpy()
            Ftr, Fc = np.zeros((len(Ztr), p)), np.zeros((Tc, p))
            for j in range(p):
                if strategy == "nodes":
                    pr, wz = smoother_values(nodes, th[j], w[j], N, L, "none" if noise == "drift" else noise, level)
                    c = np.fft.fft(values_with_shots(pr, wz, rng, shots)) / n
                    Ftr[:, j], Fc[:, j] = eval_trig(c, Ztr[:, j]), eval_trig(c, Zc[:, j])
                else:
                    pr, wz = smoother_values(Ztr[:, j], th[j], w[j], N, L, "none" if noise == "drift" else noise, level)
                    Ftr[:, j] = values_with_shots(pr, wz, rng, shots)
                    if noise == "drift":                     # level grows linearly over the test year
                        lev = level * np.arange(Tc) / (Tc - 1)
                        vals = []
                        for t in range(Tc):
                            prt, wzt = smoother_values(Zc[t:t + 1, j], th[j], w[j], N, L, "drift", lev[t])
                            vals.append(values_with_shots(prt, wzt, rng, shots)[0])
                        Fc[:, j] = vals
                    else:
                        prc, wzc = smoother_values(Zc[:, j], th[j], w[j], N, L, noise, level)
                        Fc[:, j] = values_with_shots(prc, wzc, rng, shots)
            Ftr_l.append(Ftr); Fc_l.append(Fc)
        return Ftr_l, Fc_l

    ex_tr, ex_c = evaluate("none", 0.0, "direct", None)
    mae0, crps0 = forecast(ex_tr, ex_c)
    for recal in (False, True):                       # noiseless reference, raw and after the affine recalibration
        mae_r, crps_r = forecast(ex_tr, ex_c, recal)
        rows.append(dict(dataset=name, test_year=year, protocol=protocol, noise="none", level=0.0, strategy="exact",
                         shots="exact", post="recalibrated" if recal else "raw", rel_MAE=mae_r / mae0,
                         rel_CRPS=crps_r / crps0, MAE=mae_r, CRPS=crps_r))
    # smoother-level errors and the over-rotation bound (first initialization, every smoother)
    m0 = models[0]; th0 = m0.bank.theta.detach().numpy(); w0 = m0.bank.w.detach().numpy()
    ugrid = np.linspace(0, 2 * np.pi, 721)
    for noise, levels in CONFIGS:
        for level in levels:
            for j in range(p):
                pr, wz = smoother_values(ugrid, th0[j], w0[j], N, L, "none", 0.0); f0 = pr @ wz
                pr, wz = smoother_values(ugrid, th0[j], w0[j], N, L, noise if noise != "drift" else "over-rotation", level)
                fe = pr @ wz
                prn, wzn = smoother_values(nodes, th0[j], w0[j], N, L, noise if noise != "drift" else "over-rotation", level)
                fn = eval_trig(np.fft.fft(prn @ wzn) / n, ugrid)
                dom = enc.domain(j)
                inside = (ugrid >= dom[0]) & (ugrid <= dom[1])
                brows.append(dict(dataset=name, smoother=j, noise=noise, level=level,
                                  sup_direct_err=float(np.abs(fe - f0)[inside].max()),
                                  sup_nodes_err=float(np.abs(fn - f0)[inside].max()),
                                  sup_nodes_err_all_u=float(np.abs(fn - f0).max()),
                                  sup_direct_err_all_u=float(np.abs(fe - f0).max()),
                                  bound_nodes_empirical=float(Lam * np.abs(fe - f0).max()), Lebesgue=float(Lam),
                                  sup_f=float(np.abs(f0).max()),
                                  bound_direct_theory=float(np.pi * level * K * np.abs(f0).max()),
                                  bound_nodes_theory=float(Lam * np.pi * level * K * np.abs(f0).max()),
                                  f_range=float(f0[inside].max() - f0[inside].min())))
    for noise, levels in CONFIGS:
        for level in levels:
            for strategy in ("direct", "nodes"):
                for shots in (None, SHOTS):
                    Ftr_l, Fc_l = evaluate(noise, level, strategy, shots)
                    for recal in (False, True):
                        mae, crps = forecast(Ftr_l, Fc_l, recal)
                        rows.append(dict(dataset=name, test_year=year, protocol=protocol, noise=noise, level=level,
                                         strategy=strategy, shots="exact" if shots is None else shots,
                                         post="recalibrated" if recal else "raw",
                                         rel_MAE=mae / mae0, rel_CRPS=crps / crps0, MAE=mae, CRPS=crps))
                    print(name, noise, level, strategy, shots, round(rows[-2]["rel_CRPS"], 4), round(rows[-1]["rel_CRPS"], 4),
                          flush=True)
    pd.DataFrame(rows).to_csv(OUT / "input_dependent_noise.csv", index=False)
    pd.DataFrame(brows).to_csv(OUT / "bounds.csv", index=False)


CONFIGS = [("over-rotation", [0.005, 0.01, 0.02, 0.05]), ("dep(u)", [1e-3, 3e-3, 1e-2]),
           ("ZZ(u)", [0.01, 0.03, 0.1]), ("ZZ (fixed)", [0.03, 0.1]), ("drift", [0.02, 0.05])]

if __name__ == "__main__":
    rows, brows = [], []
    rng = np.random.default_rng(38)
    for nm, yr in [("low", 2023), ("slovenska_bistrica", 2022)]:
        case(nm, yr, rows, brows, rng)
