"""
Node-based training of the sVQ-GAM (src/nodes.py): numerical check and cost.

1. Equivalence.  For given blocks, the sVQ-GAM is trained twice from the same initialization and smoothing
   parameter: with direct circuit evaluation at every input (as in the benchmark) and through the 2K+1 node values
   of each smoother.  We report the largest difference of the objective along the optimization path, of the
   gradient at initialization, of the fitted parameters and of the one-step forecasts, and the simulation time.
2. Cost.  Circuit executions per benchmark block for direct and node-based training and evaluation, for every
   block of the French/Slovenian and external benchmarks, with the counting rules of cost.py.

Usage: python scripts/node_training.py check   |   python scripts/node_training.py cost
Outputs: results/nodes/equivalence.csv, results/nodes/cost_by_block.csv, results/nodes/cost_summary.csv
"""
import sys, time, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.data import get_dataset, EXTERNAL
from src.models import AngleEncoder, QuantumBank, fit_additive, predict_additive, AdditiveNB, _t
from src.nodes import NodeQuantumBank

OUT = ROOT / "results/nodes"
OUT.mkdir(parents=True, exist_ok=True)
N, L, K = 3, 2, 6
NTH = 3 * N * (L + 1)
E_VAL, E, SEEDS, SHOTS = 400, 700, 5, 4096


def block(name, year, protocol):
    ds = get_dataset(name, protocol)
    tr, te = ds["split"](ds["df"], year)
    Dtr, Dte = ds["design"](tr), ds["design"](te)
    enc = AngleEncoder(ds["cyclic"]).fit(Dtr["Z"])
    Ztr, Zte = enc.transform(Dtr["Z"]), enc.transform(Dte["Z"])
    doms = [enc.domain(j) for j in range(Ztr.shape[1])]
    lmu = Dtr["L"].mean(0)
    return ds, Dtr, Dte, Ztr, Zte, Dtr["L"] - lmu, Dte["L"] - lmu, doms


def check(cases, epochs=E):
    rows = []
    for name, year, protocol in cases:
        ds, Dtr, Dte, Ztr, Zte, Ltr, Lte, doms = block(name, year, protocol)
        base = ROOT / ("results/external" if ds.get("external") else "results")
        lam = pickle.load(open(base / f"models/{protocol}/vqgam_{name}_{year}.pkl", "rb"))["lam"]
        p = Ztr.shape[1]
        # gradient at the initialization
        g = []
        for bank in (QuantumBank(p, N, L, seed=0), NodeQuantumBank(p, N, L, seed=0)):
            m = AdditiveNB(bank, Ltr.shape[1], doms)
            Z = _t(Ztr)
            F = m.bank(Z); c = F.mean(0)
            s = m.structural(Z, _t(Ltr), _t(Dtr["O"]), F=F, c=c)
            loss = m.nb_nll(_t(Dtr["y"])[1:], m.one_step(s, _t(Dtr["y"])), m.log_alpha).mean() + lam * m.roughness().sum()
            loss.backward()
            g.append(torch.cat([q.grad.reshape(-1) for q in m.parameters() if q.grad is not None]).numpy())
        t0 = time.time(); md, hd = fit_additive(QuantumBank(p, N, L, seed=0), Ztr, Ltr, Dtr["O"], Dtr["y"], doms, lam,
                                                 epochs=epochs)
        td = time.time() - t0
        t0 = time.time(); mn, hn = fit_additive(NodeQuantumBank(p, N, L, seed=0), Ztr, Ltr, Dtr["O"], Dtr["y"], doms,
                                                 lam, epochs=epochs)
        tn = time.time() - t0
        Zc, Lc = np.vstack([Ztr[-1:], Zte]), np.vstack([Ltr[-1:], Lte])
        Oc, yc = np.r_[Dtr["O"][-1:], Dte["O"]], np.r_[Dtr["y"][-1:], Dte["y"]]
        mud, _ = predict_additive(md, Zc, Lc, Oc, yc)
        mun, _ = predict_additive(mn, Zc, Lc, Oc, yc)
        thd = md.bank.theta.detach().numpy(); thn = mn.bank.theta.detach().numpy()
        rows.append(dict(dataset=name, test_year=year, protocol=protocol, M=len(Dtr["y"]), p=p, lam=lam, epochs=epochs,
                         grad_max_abs_diff=float(np.abs(g[0] - g[1]).max()), grad_max_abs=float(np.abs(g[0]).max()),
                         loss_max_abs_diff=float(np.max(np.abs(np.array(hd["loss"]) - np.array(hn["loss"])))),
                         theta_max_abs_diff=float(np.abs(thd - thn).max()),
                         forecast_max_rel_diff=float(np.max(np.abs(mud - mun) / mud)),
                         seconds_direct=td, seconds_nodes=tn))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "equivalence.csv", index=False)


def circuits(M, V, T, p, n_lam, nodes):
    per_epoch = (lambda m: p * (2 * K + 1) * (1 + 2 * NTH)) if nodes else (lambda m: p * (m + 2 * K + 1) * (1 + 2 * NTH))
    grid = n_lam * E_VAL * per_epoch(M - V)
    ens = SEEDS * E * per_epoch(M)
    infer = SEEDS * p * (2 * K + 1) if nodes else SEEDS * p * (M + T + 1)
    return grid, ens, infer


def cost():
    rows = []
    groups = [("France and Slovenia", ROOT / "results", ["low", "mid", "high", "slovenska_bistrica", "podravje"]),
              ("External", ROOT / "results/external", list(EXTERNAL))]
    for grp, base, dsets in groups:
        for prot in ["operational", "conditional"]:
            for d in dsets:
                M = pd.read_csv(base / f"benchmark/{prot}/metrics_{d}.csv")
                for y, g in M[M.model == "sVQ-GAM"].groupby("test_year"):
                    r = g.iloc[0]
                    n_tr, n_te = int(r.n_train), int(r.n_test)
                    mort = get_dataset(d, prot)["kind"] == "mort"
                    V = 26 if mort else 12
                    P = pickle.load(open(base / f"models/{prot}/vqgam_{d}_{y}.pkl", "rb"))
                    p, n_lam = P["p"], len(P["lam_scores"])
                    fd = ROOT / f"results/benchmark/{prot}/metrics_{d}.csv"
                    four = M[(M.model == "Fourier-GAM") & (M.test_year == y)].train_seconds
                    for nodes in (False, True):
                        gr, en, inf = circuits(n_tr, V, n_te, p, n_lam, nodes)
                        rows.append(dict(group=grp, protocol=prot, dataset=d, test_year=y, M=n_tr, T=n_te, p=p,
                                         n_lambda=n_lam, strategy="nodes" if nodes else "direct",
                                         train_circuits=gr + en, eval_circuits=inf, total_circuits=gr + en + inf,
                                         total_shots=(gr + en + inf) * SHOTS,
                                         svq_sim_seconds=float(r.train_seconds),
                                         fourier_seconds=float(four.iloc[0]) if len(four) else np.nan))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "cost_by_block.csv", index=False)
    S = T.groupby(["group", "strategy"]).agg(M_median=("M", "median"), train_median=("train_circuits", "median"),
                                             eval_median=("eval_circuits", "median"),
                                             total_median=("total_circuits", "median"),
                                             total_min=("total_circuits", "min"), total_max=("total_circuits", "max"),
                                             shots_median=("total_shots", "median"),
                                             svq_sim_s_median=("svq_sim_seconds", "median"),
                                             fourier_s_median=("fourier_seconds", "median"))
    w = T.pivot_table(index=["group", "protocol", "dataset", "test_year"], columns="strategy", values="total_circuits")
    ratio = (w["direct"] / w["nodes"]).groupby(level=0).agg(["median", "min", "max"])
    S.to_csv(OUT / "cost_summary.csv")
    ratio.to_csv(OUT / "cost_reduction.csv")
    print(S.to_string()); print(ratio)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        cases = [("slovenska_bistrica", 2022, "operational"), ("high", 2021, "operational"),
                 ("low", 2023, "conditional")]
        ep = int(sys.argv[2]) if len(sys.argv) > 2 else E
        check(cases, ep)
    else:
        cost()
