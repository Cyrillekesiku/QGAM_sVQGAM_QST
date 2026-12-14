"""LaTeX table of the numerical verification of the theory (output of tests/test_theory.py)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = {r["check"]: r for r in json.loads((ROOT / "results/theory_checks.json").read_text())}


def num(s, i=0):
    return re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", s)[i]


def sci(x):
    x = float(x)
    if x == 0:
        return "0"
    m, e = f"{x:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def get(prefix):
    return [r for k, r in R.items() if k.startswith(prefix)]


rows = []
for r in get("T1 "):
    nl = re.search(r"N=(\d) L=(\d)", r["check"])
    rows.append((r"Th.~\ref{thm:spectrum}", rf"No power above $K$ ($N={nl[1]}$, $L={nl[2]}$)",
                 rf"$\max_{{|\omega|>K}}|c_\omega|=$ {sci(num(r['detail'], 0))}", r["passed"]))
r = get("T2a")[0]
rows.append((r"Th.~\ref{thm:penalty}", r"$2K+1$ nodes reproduce the circuit", rf"max.\ error {sci(num(r['detail']))}", r["passed"]))
for r in get("T2b"):
    dom = r"$[0,2\pi)$" if "[0.000" in r["check"] else r"$[\pi/10,9\pi/10]$"
    a, b = float(num(r["detail"], 0)), float(num(r["detail"], 1))
    rows.append((r"Th.~\ref{thm:penalty}", rf"$\bm c^\dagger M_D\bm c$ vs quadrature, $D=${dom}",
                 rf"{a:.8f} vs {b:.8f}", r["passed"]))
r = get("T2c")[0]
rows.append((r"Th.~\ref{thm:penalty}", r"$M_{[0,2\pi)}=\mathrm{diag}(\omega^4)$", rf"max.\ deviation {sci(num(r['detail']))}", r["passed"]))
for r in get("T3a"):
    nl = re.search(r"N=(\d) L=(\d)", r["check"])
    rk = num(r["detail"], 0)
    rows.append((r"Props~\ref{prop:rank}, \ref{prop:cone}", rf"Jacobian rank ($N={nl[1]}$, $L={nl[2]}$)",
                 rf"{rk} $=2K+1$", r["passed"]))
r = get("T3b")[0]
rows.append((r"Prop.~\ref{prop:cone}", r"$\Phi(\bm\theta,a\bm w)=a\Phi(\bm\theta,\bm w)$", rf"max.\ deviation {sci(num(r['detail']))}", r["passed"]))
r = get("T4c")[0]
rows.append((r"Prop.~\ref{prop:shrink}(i)", r"$\sum_{\omega\neq0}\omega^4|c_\omega|^2=\sum_{\omega=1}^K2\omega^4|c_\omega|^2$",
             rf"rel.\ deviation {sci(num(r['detail']))}", r["passed"]))
r = get("T4a")[0]
rows.append((r"Prop.~\ref{prop:shrink}(ii)", r"Shrinkage factor (\ref{eq:shrink}) vs direct solution", rf"max.\ deviation {sci(num(r['detail']))}", r["passed"]))
r = get("T4b")[0]
rows.append((r"Prop.~\ref{prop:shrink}(ii)", r"Trace of hat matrix vs degrees of freedom",
             rf"{float(num(r['detail'], 0)):.8f} vs {float(num(r['detail'], 1)):.8f}", r["passed"]))
r = get("T4d")[0]
rows.append((r"Prop.~\ref{prop:shrink}(ii)", r"Shrinkage with autoregressive term ($\phi=0.7$)", rf"max.\ deviation {sci(num(r['detail']))}", r["passed"]))
r = get("T5")[0]
rows.append((r"Prop.~\ref{prop:global}", r"Hessian of the NB2 objective in $\bm c_j$ (AR(1) predictor), analytic and finite-difference",
             rf"eigenvalues in [{sci(num(r['detail'], 0))}, {float(num(r['detail'], 1)):.0f}]", r["passed"]))
r = get("T9")[0]
rows.append((r"Prop.~\ref{prop:global}", r"$\partial^2_\eta$ of the NB2 negative log-likelihood vs closed form",
             rf"{float(num(r['detail'], 0)):.6f} vs {float(num(r['detail'], 1)):.6f}", r["passed"]))
r = get("T10")[0]
rows.append((r"Prop.~\ref{prop:nodes}(i)", r"Node reconstruction, $N_{\mathrm s}=256$: bias; variance vs $\|\bm w\|_1^2/N_{\mathrm s}$",
             rf"{sci(num(r['detail'], 0))} (s.e.\ {sci(num(r['detail'], 1))}); {float(num(r['detail'], 2)):.4f} $\leq$ {float(num(r['detail'], 3)):.4f}",
             r["passed"]))
r = get("T11")[0]
rows.append((r"Prop.~\ref{prop:nodes}(ii)", r"Noisy smoother (depolarizing, relaxation, readout error) in $\T_K$",
             rf"$\max_{{|\omega|>K}}|c_\omega|=$ {sci(num(r['detail'], 0))}", r["passed"]))
r = get("T6")[0]
rows.append((r"Prop.~\ref{prop:lightcone}", r"Closed form of the naive smoother, $N=2,\ldots,6$", rf"max.\ deviation {sci(num(r['detail']))}", r["passed"]))
r = get("T7")[0]
rows.append((r"Section~\ref{sec:cost}", r"Single-shot variance vs $\|\bm w\|_1^2$",
             rf"{float(num(r['detail'], 0)):.4f} $\leq$ {float(num(r['detail'], 1)):.4f}", r["passed"]))
r = get("T8")[0]
rows.append((r"Section~\ref{sec:bivariate}", r"Thin-plate Hermitian form vs quadrature",
             rf"{float(num(r['detail'], 0)):.6f} vs {float(num(r['detail'], 1)):.6f}", r["passed"]))
assert all(p for *_, p in rows)
body = [rf"{a} & {b} & {c} \\" for a, b, c, _ in rows]
out = [r"\begin{table}[h]",
       r"\caption{Numerical verification of the exact statements of section~\ref{sec:theory} (all checks passed). "
       r"Circuits are built and simulated in Qiskit, independently of the simulator used for training; "
       r"quadratures use adaptive Gauss--Kronrod integration; random parameters, data and coefficients are drawn "
       r"with a fixed seed.}",
       r"\label{tab:checks}", r"\centering", r"\scriptsize",
       r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{6.2cm}>{\raggedright\arraybackslash}p{5.4cm}@{}}",
       r"\toprule", r"Statement & Check & Result \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
(ROOT / "results/tables/table_checks.tex").write_text("\n".join(out) + "\n")
print(len(rows), "checks written")
