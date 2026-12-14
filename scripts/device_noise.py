"""
Fitted sVQ-GAMs evaluated under device-calibrated noise models of two IBM processors.

The noise models are the calibration snapshots shipped with qiskit-ibm-runtime (FakeTorino: 133-qubit Heron r1,
CZ native; FakeBrisbane: 127-qubit Eagle r3, ECR native). They include gate-dependent depolarizing and thermal
relaxation errors with the measured T1, T2, gate durations and readout assignment errors of each qubit. Each
smoother circuit is transpiled for the device (optimization level 3, routed on the heavy-hex coupling map) and
sampled with qiskit-aer.

Two ways of evaluating a fitted smoother on a processor are compared:

* direct:  one circuit per input value: M + T executions per smoother (training window for the centring
            constants, test window for the forecasts);
* nodes:   the 2K+1 = 13 equispaced nodes of Theorem 2 only; the Fourier coefficients are obtained by a discrete
            Fourier transform and the smoother is evaluated classically at every input. The cost no longer depends
            on the length of the series, and noise is projected onto the band-limited space T_K.

and three post-processing levels: raw; readout-error mitigation (tensored inverse of the per-qubit assignment
matrices of the calibration); readout mitigation followed by the affine recalibration of each smoother on the
training window (one negative binomial GLM coefficient per smoother, AR(1) coefficient held at its fitted value).
Scores are relative to exact (noiseless, infinite-shot) evaluation of the same fitted models.

Usage: python scripts/device_noise.py [--shots 4096] [--cases low:2023,slovenska_bistrica:2022,ew_london:2006]
"""
import os
import sys
import math
import time
from pathlib import Path


def _preload_gomp():
    """On some Linux systems torch and qiskit-aer ship different OpenMP runtimes, and loading the second one
    fails with 'cannot allocate memory in static TLS block'. Preloading torch's runtime avoids the conflict."""
    if sys.platform.startswith("linux") and "LD_PRELOAD" not in os.environ:
        import importlib.util
        spec = importlib.util.find_spec("torch")
        lib = Path(spec.origin).parent / "lib/libgomp.so.1" if spec else None
        if lib is not None and lib.exists():
            os.environ["LD_PRELOAD"] = str(lib)
            os.execv(sys.executable, [sys.executable] + sys.argv)


_preload_gomp()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import qiskit_aer  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch.set_num_threads(1)
from qiskit import QuantumCircuit, transpile  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402
from qiskit_ibm_runtime.fake_provider import FakeTorino, FakeBrisbane  # noqa: E402

from src.data import get_dataset  # noqa: E402
from src.models import AngleEncoder  # noqa: E402
from src.analysis import load_vqgam  # noqa: E402
from src.qsim import RT  # noqa: E402
from src.metrics import point_metrics, crps_samples, nb_samples  # noqa: E402

OUT = ROOT / "results/device"
OUT.mkdir(parents=True, exist_ok=True)


def smoother_circuit(x, th, N, L):
    qc = QuantumCircuit(N, N)
    pairs = [(q, (q + 1) % N) for q in range(N)] if N > 2 else [(0, 1)]
    for l in range(L + 1):
        if l > 0:
            for q in range(N):
                qc.ry(float(x), q)
        for q in range(N):
            a, b, c = (float(v) for v in th[l, q])
            qc.rz(a, q); qc.ry(b, q); qc.rz(c, q)
        for c_, t in pairs:
            qc.cx(c_, t)
    qc.measure(range(N), range(N))
    return qc


class Device:
    def __init__(self, fake, shots, seed):
        self.backend = fake
        self.sim = AerSimulator.from_backend(fake, seed_simulator=seed)
        self.shots = shots
        self.layout = None
        self.stats = {}

    def run(self, circuits, N):
        """Returns <Z_q> (raw) and the per-qubit assignment matrices of the physical qubits used."""
        tq = transpile(circuits, self.backend, optimization_level=3, seed_transpiler=7,
                       initial_layout=self.layout)
        if self.layout is None:                              # fix the layout chosen for the first batch
            self.layout = [tq[0].layout.initial_layout[circuits[0].qubits[q]] for q in range(N)]
            tq = transpile(circuits, self.backend, optimization_level=3, seed_transpiler=7, initial_layout=self.layout)
            ops = tq[0].count_ops()
            self.stats = dict(two_qubit=int(sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx"))),
                              depth=int(tq[0].depth()), layout=str(self.layout))
        res = self.sim.run(tq, shots=self.shots).result()
        ez = np.zeros((len(circuits), N))
        P = np.zeros((len(circuits), 2 ** N))
        for i in range(len(circuits)):
            for bits, n in res.get_counts(i).items():
                k = int(bits, 2)                              # clbit q is bit q of k (little-endian)
                P[i, k] += n / self.shots
        idx = np.arange(2 ** N)
        signs = np.stack([1 - 2 * ((idx >> q) & 1) for q in range(N)])
        ez = P @ signs.T
        return ez, P

    def readout_inverse(self, N):
        props = self.backend.target
        mats = []
        for q in range(N):
            phys = self.layout[q]
            e = props["measure"][(phys,)].error or 0.0
            # symmetric assignment matrix with the calibrated error (the snapshots report one number per qubit)
            mats.append(np.array([[1 - e, e], [e, 1 - e]]))
        return mats


def mitigate(P, mats, N):
    """Tensored inverse of the assignment matrices applied to the measured distribution, then <Z_q>."""
    Pm = P.reshape((-1,) + (2,) * N)                         # axes: bit N-1 ... bit 0 (k = sum b_q 2^q)
    for q in range(N):
        ax = N - q                                           # axis of bit q in the reshaped array
        Minv = np.linalg.inv(mats[q])
        Pm = np.moveaxis(np.tensordot(Minv, np.moveaxis(Pm, ax, 0), axes=(1, 0)), 0, ax)
    Pm = Pm.reshape(P.shape)
    idx = np.arange(2 ** N)
    signs = np.stack([1 - 2 * ((idx >> q) & 1) for q in range(N)])
    return Pm @ signs.T


def eval_trig(c, u):
    n = len(c)
    om = np.fft.fftfreq(n, 1.0 / n).round().astype(int)
    return np.real(np.exp(1j * np.outer(u, om)) @ c)


def case(name, year, devices, shots, rng, rows, protocol="conditional", reps=1):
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
    conv = (lambda mu: 1e5 * mu / Dte["pop"][:, None]) if ds["kind"] == "mort" else (lambda mu: mu)
    N, L, K, p = P["N"], P["L"], P["K"], P["p"]
    n = 2 * K + 1
    nodes = 2 * math.pi * np.arange(n) / n

    def forecast(Ftr_list, Fc_list, recal=False):
        mus, als = [], []
        for m, Ftr, Fc in zip(models, Ftr_list, Fc_list):
            c0 = Ftr.mean(0)
            phi = float(m.phi.detach())
            a = float(torch.exp(m.log_alpha.detach()))
            if recal:
                # one NB-GLM coefficient per smoother (and for the linear terms), AR(1) coefficient held fixed:
                # eta_t = s_t + phi (log(y_{t-1}+1/2) - s_{t-1}) is linear in the coefficients of s
                import statsmodels.api as sm
                X = np.column_stack([Ftr - c0, Ltr])
                Xd = X[1:] - phi * X[:-1]
                off = Dtr["O"][1:] + phi * (np.log(Dtr["y"][:-1] + 0.5) - Dtr["O"][:-1])
                A = sm.add_constant(Xd, has_constant="add") * np.r_[1 - phi, np.ones(Xd.shape[1])]
                keep = np.r_[True, Xd.std(0) > 0]
                g = sm.GLM(Dtr["y"][1:], A[:, keep], family=sm.families.NegativeBinomial(alpha=a), offset=off).fit()
                Xc = np.column_stack([Fc - c0, Lc])
                Xcd = Xc[1:] - phi * Xc[:-1]
                Bm = (sm.add_constant(Xcd, has_constant="add") * np.r_[1 - phi, np.ones(Xcd.shape[1])])[:, keep]
                eta = Bm @ g.params + Oc[1:] + phi * (np.log(yc[:-1] + 0.5) - Oc[:-1])
            else:
                s = Oc + m.b0.item() + Lc @ m.beta.detach().numpy() + (Fc - c0).sum(1)
                eta = s[1:] + phi * (np.log(yc[:-1] + 0.5) - s[:-1])
            mus.append(np.exp(eta)); als.append(a)
        MU, AL = np.array(mus), np.array(als)
        S = nb_samples(MU, AL, n=4000, rng=rng)
        S = conv(S) if ds["kind"] == "mort" else S
        mean = S.mean(1)
        return point_metrics(y, mean, mape=False)["MAE"], crps_samples(y, S).mean()

    with torch.no_grad():
        ex_tr = [m.bank(torch.tensor(Ztr, dtype=RT)).numpy() for m in models]
        ex_c = [m.bank(torch.tensor(Zc, dtype=RT)).numpy() for m in models]
    mae0, crps0 = forecast(ex_tr, ex_c)
    rows.append(dict(dataset=name, test_year=year, protocol=protocol, device="exact", strategy="exact", post="none", shots=np.inf,
                     MAE=mae0, CRPS=crps0, rel_MAE=1.0, rel_CRPS=1.0, circuits=0))
    # the affine recalibration also changes a noiseless model (it re-estimates the smoother amplitudes on the
    # training window); this row separates that effect from the correction of noise
    mae_r, crps_r = forecast(ex_tr, ex_c, recal=True)
    rows.append(dict(dataset=name, test_year=year, device="exact", strategy="exact", post="recalibrated", shots=np.inf,
                     MAE=mae_r, CRPS=crps_r, rel_MAE=mae_r / mae0, rel_CRPS=crps_r / crps0, circuits=0))
    print(f"{name} {year} exact MAE={mae0:.4f} CRPS={crps0:.4f}; exact recalibrated MAE/exact={mae_r / mae0:.3f} "
          f"CRPS/exact={crps_r / crps0:.3f}", flush=True)
    for dname, fake, rep, strategy in [(d, f, r, s) for d, f in devices for r in range(reps) for s in ("nodes", "direct")
                                       if s == "nodes" or r == 0]:
        dev = Device(fake, shots, seed=int(rng.integers(1 << 30)))
        t0 = time.time()
        F = {"raw": ([], []), "mit": ([], [])}
        ncirc = 0
        for m in models:
            th = m.bank.theta.detach().numpy(); w = m.bank.w.detach().numpy()
            Ftr_raw, Fc_raw, Ftr_mit, Fc_mit = (np.zeros((len(Ztr), p)), np.zeros((len(Zc), p)),
                                                np.zeros((len(Ztr), p)), np.zeros((len(Zc), p)))
            for j in range(p):
                xs = nodes if strategy == "nodes" else np.r_[Ztr[:, j], Zc[:, j]]
                circs = [smoother_circuit(x, th[j], N, L) for x in xs]
                ez, Pm = dev.run(circs, N)
                ncirc += len(circs)
                ezm = mitigate(Pm, dev.readout_inverse(N), N)
                for tag, e in (("raw", ez), ("mit", ezm)):
                    f = e @ w[j]
                    if strategy == "nodes":
                        c = np.fft.fft(f) / n
                        ftr, fc = eval_trig(c, Ztr[:, j]), eval_trig(c, Zc[:, j])
                    else:
                        ftr, fc = f[:len(Ztr)], f[len(Ztr):]
                    if tag == "raw":
                        Ftr_raw[:, j], Fc_raw[:, j] = ftr, fc
                    else:
                        Ftr_mit[:, j], Fc_mit[:, j] = ftr, fc
            F["raw"][0].append(Ftr_raw); F["raw"][1].append(Fc_raw)
            F["mit"][0].append(Ftr_mit); F["mit"][1].append(Fc_mit)
        for post, (fl, fc_, rec) in {"raw": (*F["raw"], False), "readout-mitigated": (*F["mit"], False),
                                     "mitigated + recalibrated": (*F["mit"], True)}.items():
            mae, crps = forecast(fl, fc_, recal=rec)
            rows.append(dict(dataset=name, test_year=year, protocol=protocol, rep=rep, device=dname, strategy=strategy,
                             post=post, shots=shots,
                             MAE=mae, CRPS=crps, rel_MAE=mae / mae0, rel_CRPS=crps / crps0, circuits=ncirc,
                             **dev.stats))
            print(f"  {dname:9s} {strategy:6s} {post:26s} MAE/exact={mae / mae0:.3f} CRPS/exact={crps / crps0:.3f} "
                  f"circuits={ncirc} ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "device_noise.csv", index=False)


if __name__ == "__main__":
    args = sys.argv[1:]
    shots = 4096
    cases = [("low", 2023), ("slovenska_bistrica", 2022)]
    reps = int(args[args.index("--reps") + 1]) if "--reps" in args else 1     # repetitions of the node evaluation
    if "--shots" in args:
        shots = int(args[args.index("--shots") + 1])
    if "--cases" in args:
        cases = [tuple(c.split(":")) for c in args[args.index("--cases") + 1].split(",")]
    if "--append" in args and (OUT / "device_noise.csv").exists():
        rows = pd.read_csv(OUT / "device_noise.csv").to_dict("records")
    rng = np.random.default_rng(2026)
    rows = rows if "--append" in args and (OUT / "device_noise.csv").exists() else []
    devices = [("Torino", FakeTorino()), ("Brisbane", FakeBrisbane())]
    for c in cases:
        nm, yr = c[0], int(c[1])
        case(nm, yr, devices, shots, rng, rows, protocol=c[2] if len(c) > 2 else "conditional", reps=reps)
    pd.DataFrame(rows).to_csv(OUT / "device_noise.csv", index=False)
