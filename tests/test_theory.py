"""
Numerical verification of every exact statement, independently of the
PyTorch simulator used for training (circuits are built and evaluated with Qiskit; everything else is NumPy).

  T1  Theorem 1 (spectrum): a re-uploading smoother with N qubits and L uploads is a real trigonometric
      polynomial of degree K = N L (no power above K; Hermitian symmetry of the coefficients).
  T2  Theorem 2 (exact roughness): 2K+1 equispaced evaluations give the coefficients exactly, and the
      Hermitian form c^H M_D c equals the normalized integral of (f'')^2 over D (adaptive quadrature),
      for the periodic domain [0, 2 pi) and the encoding domain [pi/10, 9 pi/10].
  T3  Proposition 1 (rank bound) and Proposition 2 (open cone): the Jacobian of the parameter-to-coefficient
      map has rank exactly 2K+1 at random parameters, and f(theta, c w) = c f(theta, w).
  T4  Proposition 3 (spectral prior, shrinkage): the penalized working least-squares step on an equispaced
      grid equals c_w / (1 + 2 lam w^4 / wbar) frequency by frequency, and the trace of the hat matrix
      equals the stated effective degrees of freedom.
  T5  Proposition 4 (convexity in function space): the NB2 negative log-likelihood is convex in the
      Fourier coefficients of one smoother (Hessian positive semidefinite) for the AR(1) predictor.
  T6  Proposition 5 (backward light cone): the naive smoother equals the closed form for N = 2..6.
  T7  Shot bound: the single-shot variance of sum_q w_q z_q is at most ||w||_1^2.
  T8  Bivariate thin-plate identity: c^H (A1 (x) G2 + 2 B1 (x) B2 + G1 (x) A2) c equals the integral.
  T9  NB2 second derivative used in the proof of Proposition 4.
Run:  python tests/test_theory.py
"""
import qiskit_aer  # noqa: F401  (import before other compiled extensions: libgomp static-TLS conflict)
import math
import numpy as np
from scipy import integrate
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, SparsePauliOp

rng = np.random.default_rng(20261021)
RESULTS = []


def check(name, ok, detail):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# ----------------------------------------------------------------------------- circuits (Qiskit)
def smoother_qiskit(x, th, w, N, L):
    """sum_q w_q <Z_q> of the serial-parallel re-uploading circuit (ring of CNOTs, Rot = Rz Ry Rz)."""
    qc = QuantumCircuit(N)
    pairs = [(q, (q + 1) % N) for q in range(N)] if N > 2 else ([(0, 1)] if N == 2 else [])
    for l in range(L + 1):
        if l > 0:
            for q in range(N):
                qc.ry(x, q)
        for q in range(N):
            a, b, c = th[l, q]
            qc.rz(a, q); qc.ry(b, q); qc.rz(c, q)
        for c_, t in pairs:
            qc.cx(c_, t)
    sv = Statevector(qc)
    z = [sv.expectation_value(SparsePauliOp("I" * (N - 1 - q) + "Z" + "I" * q)).real for q in range(N)]
    return float(np.dot(w, z))


def coeffs_from_samples(vals):
    n = len(vals)
    return np.fft.fft(vals) / n                      # fft order: 0, 1, ..., K, -K, ..., -1


def omegas(K):
    n = 2 * K + 1
    return np.fft.fftfreq(n, 1.0 / n).round().astype(int)


def curvature_gram(K, a, b):
    om = omegas(K)
    d = om[None, :] - om[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        I = np.where(d == 0, 1.0 + 0j, (np.exp(1j * d * b) - np.exp(1j * d * a)) / (1j * d * (b - a)))
    return (om[:, None] ** 2) * (om[None, :] ** 2) * I


def trig_eval(c, u, deriv=0):
    om = omegas((len(c) - 1) // 2)
    return np.real(np.sum(c[None, :] * (1j * om[None, :]) ** deriv * np.exp(1j * np.outer(u, om)), 1))


# ----------------------------------------------------------------------------- T1
for N, L in [(2, 1), (3, 2), (2, 3)]:
    K = N * L
    th = rng.uniform(0, 2 * np.pi, (L + 1, N, 3)); w = rng.normal(size=N)
    n = 4 * K + 3                                      # oversampled: aliasing of |w| <= 2K+1 excluded
    u = 2 * np.pi * np.arange(n) / n
    c = np.fft.fft([smoother_qiskit(x, th, w, N, L) for x in u]) / n
    om = np.fft.fftfreq(n, 1.0 / n).round().astype(int)
    above = np.abs(c[np.abs(om) > K]).max()
    herm = max(abs(c[k] - np.conj(c[-k])) for k in range(1, K + 1))
    check(f"T1 spectrum N={N} L={L}", above < 1e-12 and herm < 1e-12,
          f"max |c_w| for |w|>K: {above:.1e}; Hermitian defect {herm:.1e}; max |c_K| {abs(c[K]):.2e}")

# ----------------------------------------------------------------------------- T2
N, L = 3, 2; K = N * L; n = 2 * K + 1
th = rng.uniform(0, 2 * np.pi, (L + 1, N, 3)); w = rng.normal(size=N)
u = 2 * np.pi * np.arange(n) / n
c = coeffs_from_samples(np.array([smoother_qiskit(x, th, w, N, L) for x in u]))
xs = rng.uniform(0, 2 * np.pi, 7)
err_interp = max(abs(trig_eval(c, np.array([x]))[0] - smoother_qiskit(x, th, w, N, L)) for x in xs)
check("T2a 2K+1 samples reproduce the circuit everywhere", err_interp < 1e-12, f"max error {err_interp:.1e}")
for a, b in [(0.0, 2 * np.pi), (np.pi / 10, 9 * np.pi / 10)]:
    form = np.real(np.conj(c) @ curvature_gram(K, a, b) @ c)
    quad = integrate.quad(lambda x: trig_eval(c, np.array([x]), 2)[0] ** 2, a, b, limit=400, epsabs=1e-13)[0] / (b - a)
    check(f"T2b roughness identity on [{a:.3f},{b:.3f}]", abs(form - quad) / quad < 1e-9,
          f"Hermitian form {form:.10f}, quadrature {quad:.10f}")
M0 = curvature_gram(K, 0, 2 * np.pi)
dev2c = np.abs(M0 - np.diag(omegas(K) ** 4.0)).max()
check("T2c periodic domain gives diag(w^4)", dev2c < 1e-9, f"max deviation {dev2c:.1e}")


# ----------------------------------------------------------------------------- T3
def coeff_map(params, N, L):
    th = params[:3 * N * (L + 1)].reshape(L + 1, N, 3); w = params[3 * N * (L + 1):]
    K = N * L; n = 2 * K + 1
    u = 2 * np.pi * np.arange(n) / n
    c = coeffs_from_samples(np.array([smoother_qiskit(x, th, w, N, L) for x in u]))
    return np.r_[c[0].real, c[1:K + 1].real, c[1:K + 1].imag]          # real coordinates of T_K (dim 2K+1)


for N, L in [(3, 2), (2, 2), (1, 3)]:
    K = N * L
    p0 = np.r_[rng.uniform(0, 2 * np.pi, 3 * N * (L + 1)), rng.normal(size=N)]
    h = 1e-6
    Jm = np.column_stack([(coeff_map(p0 + h * e, N, L) - coeff_map(p0 - h * e, N, L)) / (2 * h)
                          for e in np.eye(len(p0))])
    s = np.linalg.svd(Jm, compute_uv=False)
    rank = int((s > 1e-7 * s[0]).sum())
    check(f"T3a Jacobian rank N={N} L={L}", rank == min(2 * K + 1, len(p0)),
          f"rank {rank} (bound 2K+1 = {2 * K + 1}; {len(p0)} parameters; smallest kept s.v. {s[rank - 1]:.1e})")
p0 = np.r_[rng.uniform(0, 2 * np.pi, 27), rng.normal(size=3)]
cpos = 2.7
p1 = p0.copy(); p1[27:] *= cpos
dev3b = np.abs(coeff_map(p1, 3, 2) - cpos * coeff_map(p0, 3, 2)).max()
check("T3b cone: f(theta, c w) = c f(theta, w)", dev3b < 1e-12, f"max deviation {dev3b:.1e}")

# ----------------------------------------------------------------------------- T4
K, n, lam, wbar = 6, 52, 0.37, 2.3
u = 2 * np.pi * np.arange(n) / n
r = rng.normal(size=n)
om = np.arange(1, K + 1)
X = np.column_stack([np.cos(k * u) for k in om] + [np.sin(k * u) for k in om])   # centred smoother, real basis
# objective (wbar/2n)||r - X beta||^2 + lam * J,  J = sum_{w != 0} w^4 |c_w|^2 = sum_k k^4 (a_k^2 + b_k^2)/2
P = np.diag(np.r_[om ** 4, om ** 4] / 2.0)
beta = np.linalg.solve(wbar / n * X.T @ X + 2 * lam * P, wbar / n * X.T @ r)
ctil = np.fft.fft(r) / n
pred_a = 2 * np.real(ctil[1:K + 1]) / (1 + 2 * lam * om ** 4 / wbar)
pred_b = -2 * np.imag(ctil[1:K + 1]) / (1 + 2 * lam * om ** 4 / wbar)
H = X @ np.linalg.solve(wbar / n * X.T @ X + 2 * lam * P, wbar / n * X.T)
edf_formula = 2 * np.sum(1 / (1 + 2 * lam * om ** 4 / wbar))
check("T4a shrinkage factor (1 + 2 lam w^4 / wbar)^-1", np.allclose(beta, np.r_[pred_a, pred_b], atol=1e-12),
      f"max deviation {np.abs(beta - np.r_[pred_a, pred_b]).max():.1e}")
check("T4b effective degrees of freedom", abs(np.trace(H) - edf_formula) < 1e-10,
      f"trace {np.trace(H):.10f}, formula {edf_formula:.10f}")
# autoregressive case: the smoother enters through f(u_t) - phi f(u_t - Delta) on a circular grid
phi_ = 0.7; Delta = 2 * np.pi / n
Xa = np.column_stack([np.cos(k * u) - phi_ * np.cos(k * (u - Delta)) for k in om] +
                     [np.sin(k * u) - phi_ * np.sin(k * (u - Delta)) for k in om])
beta_a = np.linalg.solve(wbar / n * Xa.T @ Xa + 2 * lam * P, wbar / n * Xa.T @ r)
aw = 1 - phi_ * np.exp(-1j * om * Delta)
chat = np.conj(aw) * ctil[1:K + 1] / (np.abs(aw) ** 2 + 2 * lam * om ** 4 / wbar)
dev4d = np.abs(beta_a - np.r_[2 * chat.real, -2 * chat.imag]).max()
check("T4d shrinkage with autoregressive term", dev4d < 1e-12, f"max deviation {dev4d:.1e}")
# prior precision: n lam J = (1/2) c^H (2 n lam M) c on the full coefficient vector
cv = np.zeros(2 * K + 1, complex)                                     # fft order: 0, 1..K, -K..-1
cv[0] = rng.normal()
cv[1:K + 1] = rng.normal(size=K) + 1j * rng.normal(size=K)
cv[K + 1:] = np.conj(cv[1:K + 1][::-1])                                # c_{-w} = conj(c_w)
J = np.real(np.conj(cv) @ np.diag(omegas(K) ** 4.0) @ cv)
pairs = sum(2 * k ** 4 * abs(cv[k]) ** 2 for k in range(1, K + 1))
check("T4c sum over +-w equals 2 w^4 |c_w|^2 per frequency pair", abs(J - pairs) < 1e-9 * J,
      f"relative deviation {abs(J - pairs) / J:.1e}")


# ----------------------------------------------------------------------------- T5 / T9
def nb_nll(y, eta, alpha):
    r = 1 / alpha; mu = np.exp(eta)
    from scipy.special import gammaln
    return -(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))


T, K = 120, 6
xt = rng.uniform(np.pi / 10, 9 * np.pi / 10, T)
B = np.column_stack([np.cos(k * xt) for k in range(1, K + 1)] + [np.sin(k * xt) for k in range(1, K + 1)])
B = B - B.mean(0)                                                    # centring is linear in the coefficients
off = 6 + 0.2 * rng.normal(size=T); phi, alpha = 0.6, 0.01
y = rng.poisson(np.exp(off)).astype(float)


def obj(beta):
    s = off + B @ beta
    eta = s[1:] + phi * (np.log(y[:-1] + 0.5) - s[:-1])
    return nb_nll(y[1:], eta, alpha).mean()


b0 = 0.1 * rng.normal(size=2 * K)
# analytic Hessian: eta = A beta + const with A = B[1:] - phi B[:-1]; d2/deta2 of the NB2 NLL is
# (y + 1/alpha) alpha mu / (1 + alpha mu)^2 >= 0, so H = A^T diag(.) A / n is positive semidefinite
A = B[1:] - phi * B[:-1]
s_ = off + B @ b0
mu_ = np.exp(s_[1:] + phi * (np.log(y[:-1] + 0.5) - s_[:-1]))
Hs = A.T @ (((y[1:] + 1 / alpha) * alpha * mu_ / (1 + alpha * mu_) ** 2)[:, None] * A) / len(mu_)
hh = 1e-4; E = np.eye(2 * K) * hh                                    # finite-difference cross-check
Hfd = np.array([[(obj(b0 + E[i] + E[j]) - obj(b0 + E[i] - E[j]) - obj(b0 - E[i] + E[j]) + obj(b0 - E[i] - E[j]))
                 / (4 * hh * hh) for j in range(2 * K)] for i in range(2 * K)])
ev = np.linalg.eigvalsh(Hs)
fd_dev = np.abs(Hfd - Hs).max() / np.abs(Hs).max()
check("T5 convexity of the NB2 objective in the Fourier coefficients", ev.min() > 0 and fd_dev < 1e-5,
      f"Hessian eigenvalues in [{ev.min():.2e}, {ev.max():.2e}]; finite-difference relative deviation {fd_dev:.1e}")
yv, ev_, a_ = 7.0, 1.3, 0.05
f2 = (nb_nll(yv, ev_ + 1e-4, a_) - 2 * nb_nll(yv, ev_, a_) + nb_nll(yv, ev_ - 1e-4, a_)) / 1e-8
form = (yv + 1 / a_) * a_ * np.exp(ev_) / (1 + a_ * np.exp(ev_)) ** 2
check("T9 NB2 second derivative (y + 1/alpha) alpha e^eta / (1 + alpha e^eta)^2", abs(f2 - form) < 1e-5 * form,
      f"finite difference {f2:.8f}, formula {form:.8f}")

# ----------------------------------------------------------------------------- T6
dev = 0
for N in range(2, 7):
    th = rng.uniform(-np.pi, np.pi, 2 * N)
    for x in rng.uniform(0, np.pi, 4):
        qc = QuantumCircuit(N)
        for q in range(N): qc.ry(x, q)
        for q in range(N): qc.ry(th[q], q)
        for q in range(N - 1): qc.cx(q, q + 1)
        for q in range(N): qc.ry(th[N + q], q)
        ref = Statevector(qc).expectation_value(SparsePauliOp("I" * (N - 1) + "Z")).real
        closed = np.cos(th[N]) * np.cos(x + th[0]) - np.sin(th[N]) * np.sin(x + th[0]) * np.sin(x + th[1])
        dev = max(dev, abs(ref - closed))
check("T6 light-cone closed form of the naive smoother, N = 2..6", dev < 1e-12, f"max deviation {dev:.1e}")

# ----------------------------------------------------------------------------- T7
N, L = 3, 2
th = rng.uniform(0, 2 * np.pi, (L + 1, N, 3)); w = rng.normal(size=N)
qc = QuantumCircuit(N)
pairs = [(q, (q + 1) % N) for q in range(N)]
for l in range(L + 1):
    if l > 0:
        for q in range(N): qc.ry(1.1, q)
    for q in range(N):
        a, b, c_ = th[l, q]; qc.rz(a, q); qc.ry(b, q); qc.rz(c_, q)
    for c0, t in pairs: qc.cx(c0, t)
probs = Statevector(qc).probabilities()                               # little-endian bit strings
vals = np.array([sum(w[q] * (1 - 2 * ((k >> q) & 1)) for q in range(N)) for k in range(2 ** N)])
var1 = probs @ vals ** 2 - (probs @ vals) ** 2
check("T7 single-shot variance <= ||w||_1^2", var1 <= np.abs(w).sum() ** 2,
      f"variance {var1:.4f}, bound {np.abs(w).sum() ** 2:.4f}")

# ----------------------------------------------------------------------------- T8
K = 3; n = 2 * K + 1
C = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
om = omegas(K)
idx = {w_: i for i, w_ in enumerate(om)}
for w1 in om:                                                          # Hermitian symmetry c_{-w} = conj(c_w)
    for w2 in om:
        C[idx[-w1], idx[-w2]] = np.conj(C[idx[w1], idx[w2]])
C[idx[0], idx[0]] = C[idx[0], idx[0]].real
D1, D2 = (np.pi / 10, 9 * np.pi / 10), (0.0, 2 * np.pi)


def G(a, b):
    d = om[None, :] - om[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d == 0, 1.0 + 0j, (np.exp(1j * d * b) - np.exp(1j * d * a)) / (1j * d * (b - a)))


G1, G2 = G(*D1), G(*D2)
Bm1, Bm2 = om[:, None] * om[None, :] * G1, om[:, None] * om[None, :] * G2
A1, A2 = (om[:, None] ** 2) * (om[None, :] ** 2) * G1, (om[:, None] ** 2) * (om[None, :] ** 2) * G2
Mtp = np.kron(A1, G2) + 2 * np.kron(Bm1, Bm2) + np.kron(G1, A2)
cvec = C.reshape(-1)
form = np.real(np.conj(cvec) @ Mtp @ cvec)


def deriv(u1, u2, d1, d2):
    e1 = (1j * om) ** d1 * np.exp(1j * om * u1); e2 = (1j * om) ** d2 * np.exp(1j * om * u2)
    return np.real(e1 @ C @ e2)


quad = integrate.dblquad(lambda u2, u1: deriv(u1, u2, 2, 0) ** 2 + 2 * deriv(u1, u2, 1, 1) ** 2 + deriv(u1, u2, 0, 2) ** 2,
                         D1[0], D1[1], D2[0], D2[1], epsabs=1e-10, epsrel=1e-10)[0] / ((D1[1] - D1[0]) * (D2[1] - D2[0]))
check("T8 bivariate thin-plate identity", abs(form - quad) / quad < 1e-7, f"form {form:.8f}, quadrature {quad:.8f}")

# ----------------------------------------------------------------------------- T10  Proposition 5(i): nodes
N, L = 3, 2; K = N * L; n = 2 * K + 1
th = rng.uniform(0, 2 * np.pi, (L + 1, N, 3)); w = rng.normal(size=N)
idx = np.arange(2 ** N)
vals = np.array([sum(w[q] * (1 - 2 * ((k >> q) & 1)) for q in range(N)) for k in idx])


def circ_probs(x):
    qc = QuantumCircuit(N)
    for l in range(L + 1):
        if l > 0:
            for q in range(N): qc.ry(x, q)
        for q in range(N):
            a, b, c_ = th[l, q]; qc.rz(a, q); qc.ry(b, q); qc.rz(c_, q)
        for c0, t in [(q, (q + 1) % N) for q in range(N)]: qc.cx(c0, t)
    return Statevector(qc).probabilities()


nodes = 2 * np.pi * np.arange(n) / n
Pn = np.array([circ_probs(x) for x in nodes])
ftrue_nodes = Pn @ vals
uq = np.array([0.37, 1.9, 2.6])
ftrue_u = trig_eval(np.fft.fft(ftrue_nodes) / n, uq)
S_shots, R_rep = 256, 4000
est = np.zeros((R_rep, len(uq)))
for r_ in range(R_rep):
    fk = np.array([rng.multinomial(S_shots, pk) @ vals / S_shots for pk in Pn])
    est[r_] = trig_eval(np.fft.fft(fk) / n, uq)
bias = np.abs(est.mean(0) - ftrue_u).max()
se_bias = (est.std(0) / np.sqrt(R_rep)).max()
var_max = est.var(0).max()
bound = np.abs(w).sum() ** 2 / S_shots
check("T10 node reconstruction: unbiased, variance <= ||w||_1^2/S", bias < 4 * se_bias and var_max <= bound,
      f"max |bias| {bias:.1e} (Monte Carlo s.e. {se_bias:.1e}); max variance {var_max:.2e}, bound {bound:.2e}")

# ----------------------------------------------------------------------------- T11  Proposition 5(ii): noise
from qiskit.quantum_info import DensityMatrix, Kraus
from qiskit_aer.noise import depolarizing_error, amplitude_damping_error, phase_damping_error
dep1 = Kraus(depolarizing_error(0.01, 1)); dep2 = Kraus(depolarizing_error(0.03, 2))
amp = Kraus(amplitude_damping_error(0.02)); phd = Kraus(phase_damping_error(0.02))
conf = np.array([[0.97, 0.05], [0.03, 0.95]])                          # asymmetric assignment matrix


def noisy_f(x):
    qc = QuantumCircuit(N)
    for l in range(L + 1):
        if l > 0:
            for q in range(N):
                qc.ry(x, q); qc.append(amp, [q]); qc.append(phd, [q])
        for q in range(N):
            a, b, c_ = th[l, q]; qc.rz(a, q); qc.ry(b, q); qc.rz(c_, q); qc.append(dep1, [q])
        for c0, t in [(q, (q + 1) % N) for q in range(N)]:
            qc.cx(c0, t); qc.append(dep2, [c0, t])
    p = DensityMatrix(qc).probabilities()
    A = conf
    for _ in range(N - 1):
        A = np.kron(A, conf)                                             # same matrix on every qubit
    return (A @ p) @ vals


m = 4 * K + 3
us = 2 * np.pi * np.arange(m) / m
cn = np.fft.fft([noisy_f(x) for x in us]) / m
omn = np.fft.fftfreq(m, 1.0 / m).round().astype(int)
above = np.abs(cn[np.abs(omn) > K]).max()
cn13 = np.fft.fft([noisy_f(x) for x in nodes]) / n
xt = rng.uniform(0, 2 * np.pi, 5)
err11 = np.abs(trig_eval(cn13, xt) - np.array([noisy_f(x) for x in xt])).max()
check("T11 noisy smoother stays in T_K (depolarizing, relaxation, readout error)", above < 1e-12 and err11 < 1e-12,
      f"max |c_w| for |w|>K: {above:.1e}; node reconstruction error {err11:.1e}")

print()
n_fail = sum(not ok for _, ok, _ in RESULTS)
print(f"{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
if __name__ == "__main__":
    import json, pathlib
    out = pathlib.Path(__file__).resolve().parents[1] / "results/theory_checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([dict(check=a, passed=b, detail=c) for a, b, c in RESULTS], indent=1))
    assert n_fail == 0
