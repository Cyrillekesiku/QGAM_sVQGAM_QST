"""Cross-validation of the PyTorch simulator against Qiskit's exact Statevector."""
import sys, numpy as np, torch
sys.path.insert(0, __import__("pathlib").Path(__file__).resolve().parents[1].as_posix())
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, SparsePauliOp
from src.qsim import reupload_circuit, z_expect, original_vqgam_circuit, reupload_circuit_noisy

def qiskit_reupload(x, th, N, L):
    qc = QuantumCircuit(N)
    pairs = [(q, (q + 1) % N) for q in range(N)] if N > 2 else ([(0, 1)] if N == 2 else [])
    for l in range(L + 1):
        if l > 0:
            for q in range(N): qc.ry(x, q)
        for q in range(N):
            a, b, c = th[l, q]; qc.rz(a, q); qc.ry(b, q); qc.rz(c, q)
        for c_, t in pairs: qc.cx(c_, t)
    sv = Statevector(qc)
    # Qiskit is little-endian: our qubit q  <->  Pauli string position N-1-q
    return np.array([sv.expectation_value(SparsePauliOp("I" * (N - 1 - q) + "Z" + "I" * q)).real for q in range(N)])

rng = np.random.default_rng(1)
err = 0
for N, L in [(1, 2), (2, 2), (3, 2), (4, 3)]:
    th = rng.uniform(-np.pi, np.pi, (L + 1, N, 3))
    for x in rng.uniform(0, 2 * np.pi, 3):
        ours = z_expect(reupload_circuit(torch.tensor([x], dtype=torch.float64), torch.tensor(th, dtype=torch.float64), N, L), N)[0].numpy()
        err = max(err, np.abs(ours - qiskit_reupload(x, th, N, L)).max())
        noisy0 = reupload_circuit_noisy(torch.tensor([x], dtype=torch.float64), torch.tensor(th, dtype=torch.float64), N, L, p1=0, p2=0)[0].numpy()
        err = max(err, np.abs(ours - noisy0).max())
# original smoother
th = rng.uniform(-np.pi, np.pi, 8)
for x in [0.2, 1.3, 2.9]:
    qc = QuantumCircuit(4)
    for q in range(4): qc.ry(x, q)
    for q in range(4): qc.ry(th[q], q)
    for q in range(3): qc.cx(q, q + 1)
    for q in range(4): qc.ry(th[4 + q], q)
    ref = Statevector(qc).expectation_value(SparsePauliOp("IIIZ")).real
    ours = original_vqgam_circuit(torch.tensor([x], dtype=torch.float64), torch.tensor(th, dtype=torch.float64)).item()
    closed = np.cos(th[4]) * np.cos(x + th[0]) - np.sin(th[4]) * np.sin(x + th[0]) * np.sin(x + th[1])
    err = max(err, abs(ref - ours), abs(ref - closed))
print("max abs deviation from Qiskit:", err)
assert err < 1e-12  # double precision throughout
print("PASS")
