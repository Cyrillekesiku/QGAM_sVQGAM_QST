"""
Circuit-level analysis of the PQC smoothers.

  A  light-cone / Fourier-support analysis (naive vs. VQ-GAM smoother)
  B  expressibility (KL to Haar fidelity law, Sim et al. 2019) and Meyer-Wallach entangling capability
  C  gradient variance vs. register width (barren-plateau scaling), local vs. global readout
  D  Jacobian (Fisher) rank of a univariate smoother vs. the 2K+1 bound
  E  hardware resources after transpilation to a heavy-hex-style native gate set
"""
import sys, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.qsim import reupload_circuit, original_vqgam_circuit, z_expect, RT, DT
from src.models import fourier_coefficients

OUT = ROOT / "results/quantum"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
torch.manual_seed(7)


def f_ours(u, th, N, L, w=None):
    ez = z_expect(reupload_circuit(u, th, N, L), N)
    return ez @ (w if w is not None else torch.ones(N, dtype=RT) / N)


# ----------------------------------------------------------------------------- A
def spectrum_support(n_draw=400):
    rows = []
    configs = [("naive N=4 L=1 (Z0)", None), ("VQ-GAM N=3 L=1", (3, 1)), ("VQ-GAM N=3 L=2", (3, 2)),
               ("VQ-GAM N=3 L=3", (3, 3)), ("VQ-GAM N=2 L=2", (2, 2)), ("VQ-GAM N=4 L=2", (4, 2))]
    Kmax = 12
    n = 2 * Kmax + 1
    u = 2 * math.pi * torch.arange(n, dtype=RT) / n
    for name, cfg in configs:
        P = []
        for _ in range(n_draw):
            if cfg is None:
                th = torch.tensor(rng.uniform(-math.pi, math.pi, 8))
                v = original_vqgam_circuit(u, th, 4, 1)
            else:
                N, L = cfg
                th = torch.tensor(rng.uniform(0, 2 * math.pi, (L + 1, N, 3)))
                w = torch.tensor(rng.normal(size=N))
                v = f_ours(u, th, N, L, w)
            c = fourier_coefficients(v[:, None])[:, 0].numpy()
            P.append(np.abs(c) ** 2)
        P = np.array(P)
        om = np.fft.fftfreq(n, 1 / n).round().astype(int)
        for k in range(0, Kmax + 1):
            pw = P[:, om == k].sum(1) + (P[:, om == -k].sum(1) if k > 0 else 0)
            rows.append(dict(config=name, omega=k, mean_power=pw.mean(), p95_power=np.quantile(pw, 0.95),
                             frac_nonzero=(pw > 1e-14).mean(),
                             K_theory=(2 if cfg is None else cfg[0] * cfg[1])))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "A_fourier_support.csv", index=False)
    # dead-parameter census for the original smoother
    th = torch.tensor(rng.uniform(-math.pi, math.pi, 8), requires_grad=True)
    xs = torch.tensor(rng.uniform(0, math.pi, 64))
    g = torch.autograd.grad(original_vqgam_circuit(xs, th).sum(), th)[0].abs().numpy()
    G = []
    for _ in range(200):
        th = torch.tensor(rng.uniform(-math.pi, math.pi, 8), requires_grad=True)
        G.append(torch.autograd.functional.jacobian(lambda t: original_vqgam_circuit(xs, t), th).abs().max(0).values.numpy())
    G = np.array(G).max(0)
    json.dump({"max_abs_gradient_per_parameter": G.tolist(),
               "parameter_labels": [f"theta_1,{q}" for q in range(4)] + [f"theta_2,{q}" for q in range(4)]},
              open(OUT / "A_original_dead_parameters.json", "w"), indent=1)
    print(T.pivot(index="omega", columns="config", values="mean_power").round(4))
    print("original |dF/dtheta| max:", np.round(G, 6))


# ----------------------------------------------------------------------------- B
def haar_fidelity_pdf(F, d):
    return (d - 1) * (1 - F) ** (d - 2)


def expressibility_entanglement(n_pairs=3000, bins=75):
    rows = []
    configs = [("naive N=4 L=1", "orig", 4, 1)] + [(f"VQ-GAM N={N} L={L}", "ours", N, L)
                                                       for N, L in [(2, 2), (3, 1), (3, 2), (3, 3), (4, 2)]]
    for name, kind, N, L in configs:
        def states(m):
            x = torch.tensor(rng.uniform(0, math.pi, m))
            if kind == "orig":
                from src.qsim import zero_state, apply_1q, ry_mat, apply_cnot
                th = torch.tensor(rng.uniform(-math.pi, math.pi, (m, 8)))
                psi = zero_state(m, 4)
                for q in range(4): psi = apply_1q(psi, ry_mat(x), q, 4)
                for q in range(4): psi = apply_1q(psi, ry_mat(th[:, q]), q, 4)
                for q in range(3): psi = apply_cnot(psi, q, q + 1, 4)
                for q in range(4): psi = apply_1q(psi, ry_mat(th[:, 4 + q]), q, 4)
                return psi
            th = torch.tensor(rng.uniform(0, 2 * math.pi, (m, L + 1, N, 3)))
            return reupload_circuit(x, th, N, L)
        a, b = states(n_pairs), states(n_pairs)
        F = ((a.conj() * b).sum(1).abs() ** 2).numpy()
        d = 2 ** N
        h, e = np.histogram(F, bins=bins, range=(0, 1))
        p = h / h.sum()
        q = np.array([(1 - e[i]) ** (d - 1) - (1 - e[i + 1]) ** (d - 1) for i in range(bins)])
        m = p > 0
        kl = float(np.sum(p[m] * np.log(p[m] / q[m])))
        # Meyer-Wallach Q = 2 (1 - 1/N sum_k Tr rho_k^2)
        psi = a.reshape((n_pairs,) + (2,) * N)
        pur = []
        for k in range(N):
            v = psi.movedim(k + 1, 1).reshape(n_pairs, 2, -1)
            rho = v @ v.conj().transpose(1, 2)
            pur.append((rho.abs() ** 2).sum((1, 2)).real)
        Q = (2 * (1 - torch.stack(pur).mean(0))).numpy()
        rows.append(dict(config=name, qubits=N, layers=L, expressibility_KL=kl, MW_entanglement_mean=Q.mean(),
                         MW_entanglement_sd=Q.std()))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "B_expressibility_entanglement.csv", index=False)
    print(T.round(4))


# ----------------------------------------------------------------------------- C
def gradient_variance(n_samples=300):
    rows = []
    for N in range(2, 11):
        for L in [2, 4]:
            for readout in ["local Z0", "global Z^N"]:
                grads = []
                th = torch.tensor(rng.uniform(0, 2 * math.pi, (n_samples, L + 1, N, 3)), requires_grad=True)
                x = torch.tensor(rng.uniform(0, math.pi, n_samples))
                psi = reupload_circuit(x, th, N, L)
                if readout.startswith("local"):
                    o = z_expect(psi, N)[:, 0]
                else:
                    idx = torch.arange(2 ** N)
                    par = torch.tensor([bin(i).count("1") % 2 for i in range(2 ** N)], dtype=RT)
                    o = ((psi.conj() * psi).real * (1 - 2 * par)).sum(1)
                g = torch.autograd.grad(o.sum(), th)[0][:, 0, 0, 1].numpy()     # d/d theta_{0,q0,y}
                rows.append(dict(N=N, L=L, readout=readout, grad_var=float(np.var(g))))
        print("N", N, "done")
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "C_gradient_variance.csv", index=False)
    print(T.pivot_table(index="N", columns=["readout", "L"], values="grad_var").round(5))


# ----------------------------------------------------------------------------- D
def jacobian_rank():
    rows = []
    for N, L in [(1, 1), (1, 3), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3), (4, 2)]:
        ranks = []
        for _ in range(20):
            th0 = torch.tensor(rng.uniform(0, 2 * math.pi, (L + 1, N, 3)))
            w0 = torch.tensor(rng.normal(size=N))
            xs = torch.linspace(0, 2 * math.pi, 200, dtype=RT)

            def fn(flat):
                th = flat[:th0.numel()].reshape(th0.shape)
                w = flat[th0.numel():]
                return f_ours(xs, th, N, L, w)
            J = torch.autograd.functional.jacobian(fn, torch.cat([th0.reshape(-1), w0])).numpy()
            s = np.linalg.svd(J, compute_uv=False)
            ranks.append(int((s > 1e-8 * s[0]).sum()))
        rows.append(dict(N=N, L=L, n_params=3 * N * (L + 1) + N, K=N * L, bound_2K_plus_1=2 * N * L + 1,
                         rank_median=int(np.median(ranks)), rank_max=int(max(ranks))))
    # original
    ranks = []
    for _ in range(20):
        th0 = torch.tensor(rng.uniform(-math.pi, math.pi, 8))
        xs = torch.linspace(0, 2 * math.pi, 200, dtype=RT)
        J = torch.autograd.functional.jacobian(lambda t: original_vqgam_circuit(xs, t), th0).numpy()
        s = np.linalg.svd(J, compute_uv=False)
        ranks.append(int((s > 1e-8 * s[0]).sum()))
    rows.append(dict(N=4, L=1, n_params=8, K=2, bound_2K_plus_1=5, rank_median=int(np.median(ranks)),
                     rank_max=int(max(ranks)), note="naive smoother (light-cone K=2)"))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "D_jacobian_rank.csv", index=False)
    print(T)


# ----------------------------------------------------------------------------- E
def resources():
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit import ParameterVector
    from qiskit.transpiler import CouplingMap
    rows = []

    def ours(N, L):
        x = ParameterVector("x", 1)
        t = ParameterVector("t", 3 * N * (L + 1))
        qc = QuantumCircuit(N)
        k = 0
        pairs = [(q, (q + 1) % N) for q in range(N)] if N > 2 else ([(0, 1)] if N == 2 else [])
        for l in range(L + 1):
            if l > 0:
                for q in range(N): qc.ry(x[0], q)
            for q in range(N):
                qc.rz(t[k], q); qc.ry(t[k + 1], q); qc.rz(t[k + 2], q); k += 3
            for c, tt in pairs: qc.cx(c, tt)
        qc.measure_all()
        return qc

    def orig():
        x = ParameterVector("x", 1); t = ParameterVector("t", 8)
        qc = QuantumCircuit(4)
        for q in range(4): qc.ry(x[0], q)
        for q in range(4): qc.ry(t[q], q)
        for q in range(3): qc.cx(q, q + 1)
        for q in range(4): qc.ry(t[4 + q], q)
        qc.measure_all()
        return qc
    for name, qc in [("naive N=4 L=1", orig())] + [(f"VQ-GAM N={N} L={L}", ours(N, L)) for N, L in [(3, 1), (3, 2), (3, 3), (4, 2)]]:
        N = qc.num_qubits
        cm = CouplingMap.from_line(max(N, 2))
        tq = transpile(qc, basis_gates=["cz", "rz", "sx", "x"], coupling_map=cm, optimization_level=3, seed_transpiler=1)
        ops = tq.count_ops()
        rows.append(dict(config=name, qubits=N, logical_cnot=qc.count_ops().get("cx", 0),
                         native_cz=ops.get("cz", 0), native_1q=ops.get("sx", 0) + ops.get("x", 0) + ops.get("rz", 0),
                         depth_native=tq.depth(), parameters=len([p for p in qc.parameters if p.name.startswith("t")])))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "E_resources.csv", index=False)
    print(T)


# ----------------------------------------------------------------------------- F
def realizability(n_targets=40, steps=1500, restarts=2):
    """Can the circuit realize arbitrary elements of T_K?  Random targets g = sum_w c_w e^{iwu} with
    Gaussian coefficients (variance (1+|w|)^-s, s in {0, 2}), normalized to unit sup-norm, are fitted
    by least squares on 4K+4 equispaced points (enough to identify g exactly). We report the relative
    L2 error ||f - g|| / ||g|| on a fine grid; the classical Fourier basis attains 0 by construction."""
    rows = []
    for (N, L) in [(3, 1), (3, 2), (2, 2), (1, 3)]:
        K = N * L
        u = torch.linspace(0, 2 * math.pi, 4 * K + 4 + 1, dtype=RT)[:-1]
        uf = torch.linspace(0, 2 * math.pi, 400, dtype=RT)
        for s_ in [0.0, 2.0]:
            for t in range(n_targets):
                om = np.arange(1, K + 1)
                sd = (1 + om) ** (-s_ / 2)
                a, b = rng.normal(size=K) * sd, rng.normal(size=K) * sd
                c0 = rng.normal() * 0.5

                def g(x):
                    return c0 + (torch.cos(x[:, None] * torch.tensor(om, dtype=RT)) @ torch.tensor(a)
                                 + torch.sin(x[:, None] * torch.tensor(om, dtype=RT)) @ torch.tensor(b))
                scale = g(uf).abs().max()
                gt, gf = g(u) / scale, g(uf) / scale
                best = np.inf
                for r in range(restarts):
                    th = torch.tensor(rng.uniform(0, 2 * math.pi, (L + 1, N, 3)), requires_grad=True)
                    w = torch.tensor(rng.normal(size=N) * 0.5, requires_grad=True)
                    opt = torch.optim.Adam([th, w], lr=0.05)
                    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
                    for it in range(steps):
                        opt.zero_grad()
                        loss = ((f_ours(u, th, N, L, w) - gt) ** 2).mean()
                        loss.backward(); opt.step(); sch.step()
                    with torch.no_grad():
                        err = (torch.linalg.norm(f_ours(uf, th, N, L, w) - gf) / torch.linalg.norm(gf)).item()
                    best = min(best, err)
                rows.append(dict(N=N, L=L, K=K, decay_s=s_, target=t, rel_L2_error=best))
            g_ = pd.DataFrame([r for r in rows if r["N"] == N and r["L"] == L and r["decay_s"] == s_])
            print(N, L, s_, "median", g_.rel_L2_error.median(), "p90", g_.rel_L2_error.quantile(0.9), flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "F_realizability.csv", index=False)
    print(T.groupby(["N", "L", "decay_s"]).rel_L2_error.describe(percentiles=[0.5, 0.9]).round(4))


if __name__ == "__main__":
    which = sys.argv[1:] or ["A", "B", "C", "D", "E"]
    for w in which:
        {"A": spectrum_support, "B": expressibility_entanglement, "C": gradient_variance,
         "D": jacobian_rank, "E": resources, "F": realizability}[w]()
