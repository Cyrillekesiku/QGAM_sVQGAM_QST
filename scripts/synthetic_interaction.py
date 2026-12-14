"""
Bivariate smoothers on series with planted season x temperature interactions.

Covariates are the real season angle, temperature (week t) and population of the low-altitude French stratum
(2018-2023).  Weekly death counts are simulated from

    log mu_t = log P_t + b + f_1(u_1t) + f_2(u_2t) + gamma * g(u_1t, u_2t),      y_t ~ NB2(mu_t, alpha),

with u_1 the season angle, u_2 the encoded temperature (training min-max onto [delta, pi - delta], as in the models),
f_1(u) = 0.15 cos u, f_2(u) = 0.08 cos 2u, alpha = 0.002 and an interaction g standardized to unit standard deviation
over the observed inputs.  Interaction patterns:

    none          gamma = 0
    smooth        g ~ cos u_1 cos u_2                                   (rank one, frequencies 1 x 1)
    rank-two      g ~ cos u_1 cos 2u_2 + sin 2u_1 sin u_2              (rank two, frequencies <= 2)
    high          g ~ cos 3u_1 cos 4u_2                                 (rank one, frequencies 3 x 4)
    full-rank     g ~ sum c_{w1 w2} e^{i(w1 u1 + w2 u2)}, |w| <= 6,  c ~ N(0, (1 + |w1| + |w2|)^-4)  (full rank)

and gamma = 0.10 (all patterns) or 0.05 (smooth, full-rank) on the log scale.  Each replicate draws new counts
(and a new full-rank tensor).  The models are fitted on 2018-2022 and forecast 2023 one step ahead with the settings of the benchmark (forward-validated lambda,
700 epochs):  additive sVQ-GAM, sVQ-GAM-2D (both trained through their node values, src/nodes.py, which gives the
same estimator as direct training), low-rank (rank 2) Fourier-GAM-2D and full tensor Fourier-GAM-2D.
Reported: test CRPS and the root-mean-square error of the estimated log mean relative to the truth (structural predictor, centred), over the test weeks and over the training weeks.

Usage: python scripts/synthetic_interaction.py run <pattern> <gamma> <rep0> <rep1>   then   ... summary
Outputs: results/synthetic/rows_<pattern>_<gamma>_<rep>.csv, results/synthetic/summary.csv
"""
import sys, time, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.data import get_dataset
from src.models import AngleEncoder, structural_mu
from src.interact import InteractionBank
from src.nodes import NodeQuantumBank, NodeInteractionBank
from src.metrics import nb_samples, crps_samples

spec = importlib.util.spec_from_file_location("bench", ROOT / "scripts/benchmark.py")
bench = importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)

OUT = ROOT / "results/synthetic"
OUT.mkdir(parents=True, exist_ok=True)
ALPHA, B0 = 0.002, np.log(19.0 / 1e5)
FAMILIES = [("Additive sVQ-GAM", "additive", [0, 1]),
            ("sVQ-GAM-2D", "quantum", [0, 1]),
            ("Low-rank Fourier-GAM-2D", "lowrank", [0, 1]),
            ("Fourier-GAM-2D", "tensor", [0])]
CONFIGS = [("none", 0.0), ("smooth", 0.1), ("full-rank", 0.1), ("rank-two", 0.1), ("high", 0.1), ("smooth", 0.05),
           ("full-rank", 0.05)]


def interaction(pattern, u1, u2, rng):
    if pattern == "smooth":
        return np.cos(u1) * np.cos(u2)
    if pattern == "rank-two":
        return np.cos(u1) * np.cos(2 * u2) + np.sin(2 * u1) * np.sin(u2)
    if pattern == "high":
        return np.cos(3 * u1) * np.cos(4 * u2)
    if pattern == "full-rank":
        w = np.arange(-6, 7)
        W1, W2 = np.meshgrid(w, w, indexing="ij")
        sd = (1.0 + np.abs(W1) + np.abs(W2)) ** -2
        C = (rng.standard_normal(W1.shape) + 1j * rng.standard_normal(W1.shape)) * sd
        C = C + np.conj(C[::-1, ::-1])                       # real function
        return np.real(np.einsum("ab,tab->t", C, np.exp(1j * (W1[None] * u1[:, None, None] + W2[None] * u2[:, None, None]))))
    return np.zeros_like(u1)


def simulate(pattern, gamma, rep):
    ds = get_dataset("low", "conditional")
    d = ds["df"].copy()
    tr, te = ds["split"](d, 2023)
    Dtr, Dte = ds["design"](tr), ds["design"](te)
    X = np.vstack([Dtr["Z"][:, :2], Dte["Z"][:, :2]])        # season angle, temperature of week t
    enc = AngleEncoder([True, False]).fit(Dtr["Z"][:, :2])
    U = enc.transform(X)
    u1, u2 = U[:, 0], U[:, 1]
    rng = np.random.default_rng([37, rep, int(1000 * gamma), len(pattern)])
    g = interaction(pattern, u1, u2, rng)
    g = (g - g[:len(Dtr["y"])].mean()) / (g[:len(Dtr["y"])].std() + 1e-12) if pattern != "none" else g
    eta = B0 + 0.15 * np.cos(u1) + 0.08 * np.cos(2 * u2) + gamma * g
    pop = np.r_[Dtr["pop"], Dte["pop"]]
    mu = pop * np.exp(eta)
    lam_ = rng.gamma(1 / ALPHA, mu * ALPHA)
    y = rng.poisson(lam_).astype(float)
    n = len(Dtr["y"])
    return dict(X=X, U=U, eta=eta, y=y, pop=pop, n=n, rng=rng)


def fit_and_score(sim, label, fam, seeds):
    X, y, pop, n = sim["X"], sim["y"], sim["pop"], sim["n"]
    enc = AngleEncoder([True, False]).fit(X[:n])
    Z = enc.transform(X)
    doms = [enc.domain(j) for j in range(2)]
    O = np.log(pop)
    Lx = np.zeros((len(y), 0))
    Ztr, Zte, Otr, Ote, ytr, yte = Z[:n], Z[n:], O[:n], O[n:], y[:n], y[n:]
    if fam == "additive":
        fn = lambda s: NodeQuantumBank(2, 3, 2, seed=s)
    elif fam == "quantum":                                 # node-based evaluation: same estimator, fewer circuits
        fn = lambda s: NodeInteractionBank(InteractionBank("quantum", 2, doms, seed=s))
    else:
        fn = lambda s: InteractionBank(fam, 2, doms, seed=s)
    t0 = time.time()
    ms, MU, AL, lam, sc, hists = bench.additive_family(fn, Ztr, Lx[:n], Otr, ytr, Zte, Lx[n:], Ote, yte, doms, 26, seeds)
    rng = np.random.default_rng(5)
    S = nb_samples(MU, AL, n=4000, rng=rng)
    rate_te = 1e5 * yte / pop[n:]
    S = 1e5 * S / pop[n:][:, None]
    crps = crps_samples(rate_te, S).mean()
    # recovery of the log mean: structural predictor (offset removed), averaged over initializations, centred
    s_hat = np.mean([np.log(structural_mu(m, Z, Lx, O)) - O for m in ms], 0)
    err = s_hat - sim["eta"]
    err_tr, err_te = err[:n] - err[:n].mean(), err[n:] - err[:n].mean()
    return dict(model=label, lam=lam, CRPS=crps, rmse_logmu_train=float(np.sqrt(np.mean(err_tr ** 2))),
                rmse_logmu_test=float(np.sqrt(np.mean(err_te ** 2))), n_params=ms[0].bank.n_params(),
                seconds=time.time() - t0, phi=float(np.mean([float(m.phi) for m in ms])))


def run(pattern, gamma, r0, r1):
    for rep in range(r0, r1):
        f = OUT / f"rows_{pattern}_{gamma}_{rep}.csv"
        if f.exists():
            continue
        sim = simulate(pattern, gamma, rep)
        rows = []
        for label, fam, seeds in FAMILIES:
            r = fit_and_score(sim, label, fam, seeds)
            r.update(pattern=pattern, gamma=gamma, rep=rep)
            rows.append(r)
            print(pattern, gamma, rep, label, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()},
                  flush=True)
        pd.DataFrame(rows).to_csv(f, index=False)


def summary():
    T = pd.concat([pd.read_csv(f) for f in OUT.glob("rows_*.csv")])
    T.to_csv(OUT / "all_rows.csv", index=False)
    ref = T[T.model == "Additive sVQ-GAM"].set_index(["pattern", "gamma", "rep"])
    T["rel_CRPS_vs_additive"] = [100 * (r.CRPS / ref.loc[(r.pattern, r.gamma, r.rep), "CRPS"] - 1) for r in T.itertuples()]
    q2 = T[T.model == "sVQ-GAM-2D"].set_index(["pattern", "gamma", "rep"])
    T["rmse_ratio_vs_2D"] = [r.rmse_logmu_test / q2.loc[(r.pattern, r.gamma, r.rep), "rmse_logmu_test"]
                             for r in T.itertuples()]
    S = T.groupby(["pattern", "gamma", "model"]).agg(reps=("rep", "count"), CRPS=("CRPS", "mean"),
                                                      rel_CRPS_vs_additive=("rel_CRPS_vs_additive", "mean"),
                                                      rel_CRPS_sd=("rel_CRPS_vs_additive", "std"),
                                                      rmse_test=("rmse_logmu_test", "mean"),
                                                      rmse_train=("rmse_logmu_train", "mean"),
                                                      n_params=("n_params", "first"))
    S.to_csv(OUT / "summary.csv")
    print(S.round(4).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    elif sys.argv[1] == "all":                     # replicate-major order: every configuration gets rep 0 first
        for rep in range(int(sys.argv[2]), int(sys.argv[3])):
            for pat, gam in CONFIGS:
                run(pat, gam, rep, rep + 1)
    else:
        run(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
