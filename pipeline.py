
"""
Entry point for the experiments.

    python pipeline.py list                      list the stages, their outputs and rough run times
    python pipeline.py status                    show which results already exist
    python pipeline.py check                     check the installation and run the theory tests (about 2 min)
    python pipeline.py run <stage> [<stage> ...] [--jobs N]
    python pipeline.py run all [--jobs N]        run every stage in order (about 16 h on two CPU cores)
    python pipeline.py smoke                     run one benchmark block with reduced settings (about 2 min)

Each stage only calls scripts from scripts/, and any of them can also be run by hand.
Only the `external` stage resumes from results that are already on disk; the others start from scratch.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
FR = ["low", "mid", "high", "slovenska_bistrica", "podravje"]


def S(script, *args):
    return [PY, str(ROOT / "scripts" / script), *map(str, args)]


def parallel(cmds, jobs):
    """Run independent commands with at most `jobs` processes at a time."""
    running, queue, failed = [], list(cmds), []
    while queue or running:
        while queue and len(running) < jobs:
            c = queue.pop(0)
            print("  $", " ".join(Path(x).name if i < 2 else x for i, x in enumerate(c)), flush=True)
            running.append((c, subprocess.Popen(c, cwd=ROOT)))
        time.sleep(1)
        for item in list(running):
            if item[1].poll() is not None:
                running.remove(item)
                if item[1].returncode:
                    failed.append(item[0])
    if failed:
        raise SystemExit(f"{len(failed)} command(s) failed: {failed}")


# stage name -> (description, rough time on two cores, function of the number of jobs returning the command
# groups; groups run one after the other, commands inside a group run in parallel)
STAGES = {
    "data": ("French strata and external weekly series (data/processed)", "1 min",
             lambda j: [[S("build_dataset.py")], [S("build_external.py", "--download")]]),
    "tests": ("simulator vs Qiskit; numerical verification of every theorem (results/theory_checks.json)", "2 min",
              lambda j: [[[PY, str(ROOT / "tests/test_qsim.py")]], [[PY, str(ROOT / "tests/test_theory.py")]]]),
    "eda": ("descriptive analysis, data figure and time-series diagnostics", "2 min", lambda j: [[S("eda.py")]]),
    "benchmark": ("rolling-origin benchmark, France and Slovenia, both protocols (results/benchmark)", "6 h",
                  lambda j: [[S("benchmark.py", p, d) for p in ("operational", "conditional") for d in FR],
                             [S("benchmark.py", p, *FR, "--fourier0-only") for p in ("operational", "conditional")]]),
    "external": ("external validation, England and Wales and Chicago (results/external), resumable", "6 h",
                 lambda j: [[S("run_external.py", j, "--reset")]]),
    "quantum": ("circuit diagnostics, shots and phenomenological noise, ablations, device-calibrated noise", "1 h",
                lambda j: [[S("quantum_diagnostics.py", "A", "B", "C", "D", "E", "F"), S("ablation_noise.py", "robust", "ablate")],
                           [S("device_noise.py", "--shots", 4096, "--reps", 5, "--cases",
                              "low:2023,slovenska_bistrica:2022,ew_london:2006:operational")]]),
    "analysis": ("inference, equivalence robustness, bootstrap curves, Lyme sensitivity, cost, specificity, headroom, interactions, excess",
                 "3 h",
                 lambda j: [[S("inference.py", "operational", "conditional"),
                             S("inference.py", "--external", "operational", "conditional"), S("excess_mortality.py")],
                            [S("bootstrap_curves.py", *FR), S("bootstrap_surrogate.py", *FR), S("lyme_sensitivity.py"),
                             S("cost.py")],
                            [S("quantum_specificity.py", "A", "B", "C", "D", "E", "F", "G"), S("headroom.py")],
                            [S("interaction.py", p, *FR) for p in ("operational", "conditional")],
                            [S("interaction_summary.py", "latex"),
                             S("quantum_specificity.py", "--external", "A", "G", "E"), S("london2003_check.py"),
                             S("fitted_rank.py"), S("equivalence_robustness.py")]]),
    "sensitivity": ("node-based training check and cost, smoothing-parameter uncertainty, higher-order dependence, "
                    "hybrids, planted interactions, input-dependent errors", "6 h",
                 lambda j: [[S("node_training.py", "check"), S("node_training.py", "cost")],
                            [S("lambda_uncertainty.py", p, *FR) for p in ("operational", "conditional")],
                            [S("dependence.py", p, *FR) for p in ("operational", "conditional")],
                            [S("hybrid.py", "run", "fr"), S("hybrid.py", "run", "ext"),
                             S("input_dependent_noise.py")],
                            [S("synthetic_interaction.py", "all", 0, 3)],
                            [S("lambda_uncertainty.py", "summary"), S("dependence.py", "summary"),
                             S("hybrid.py", "summary"), S("synthetic_interaction.py", "summary")],
                            [S("sensitivity_tables.py"), S("fig_synthetic.py")]]),
    "figures": ("all figures (figures/*.pdf, *.png)", "10 min",
                lambda j: [[S("interpretation.py"), S("fig_quantum.py"), S("fig_forecasts.py"),
                            S("fig_excess_extended.py"), S("fig_regularization.py"), S("external_results.py"),
                            S("fig_device.py")]]),
    "tables": ("summary tables in LaTeX (results/tables)", "1 min",
               lambda j: [[S("tables.py"), S("theory_table.py"), S("external_data_table.py")]]),
}
ORDER = list(STAGES)


def run(stages, jobs):
    for st in stages:
        desc, eta, fn = STAGES[st]
        print(f"\n== {st}: {desc} (about {eta})", flush=True)
        t0 = time.time()
        for g in fn(jobs):
            parallel(g, jobs)
        print(f"== {st} done in {(time.time() - t0) / 60:.1f} min", flush=True)


def status():
    checks = {
        "data/processed (France)": ROOT / "data/processed/cohort_weekly_low.csv",
        "data/processed/external": ROOT / "data/processed/external/chicago.csv",
        "theory checks": ROOT / "results/theory_checks.json",
        "benchmark, operational": ROOT / "results/benchmark/operational/metrics_podravje.csv",
        "benchmark, conditional": ROOT / "results/benchmark/conditional/metrics_podravje.csv",
        "external, operational": ROOT / "results/external/benchmark/operational/metrics_chicago.csv",
        "external, conditional": ROOT / "results/external/benchmark/conditional/metrics_chicago.csv",
        "inference": ROOT / "results/inference/operational/block_bootstrap_relative_differences.csv",
        "external inference": ROOT / "results/external/inference/operational/block_bootstrap_relative_differences.csv",
        "device-calibrated noise": ROOT / "results/device/device_noise.csv",
        "sensitivity analyses": ROOT / "results/synthetic/summary.csv",
    }
    for k, f in checks.items():
        print(f"  [{'x' if f.exists() else ' '}] {k:28s} {f.relative_to(ROOT)}")


def smoke():
    env = dict(os.environ, QGAM_QUICK="1")
    subprocess.run([PY, str(ROOT / "tests/test_qsim.py")], check=True)
    subprocess.run(S("benchmark.py", "operational", "ew_london", "--years", "2006"), env=env, check=True, cwd=ROOT)
    print("smoke test passed; results in results/_smoke")


def check():
    import importlib.util
    missing = [m for m in ("numpy", "pandas", "scipy", "torch", "qiskit", "qiskit_aer", "qiskit_ibm_runtime",
                           "statsmodels", "pygam", "lightgbm", "sklearn", "matplotlib", "pyreadr")
               if importlib.util.find_spec(m) is None]
    if missing:
        raise SystemExit(f"missing packages: {missing}; run  pip install -r requirements.txt")
    run(["tests"], 1)


if __name__ == "__main__":
    a = sys.argv[1:]
    jobs = 2
    if "--jobs" in a:
        i = a.index("--jobs"); jobs = int(a[i + 1]); del a[i:i + 2]
    if not a or a[0] in ("-h", "--help", "help"):
        print(__doc__)
    elif a[0] == "list":
        for k, (d, eta, _) in STAGES.items():
            print(f"  {k:12s} {eta:>7s}  {d}")
    elif a[0] == "status":
        status()
    elif a[0] == "check":
        check()
    elif a[0] == "smoke":
        smoke()
    elif a[0] == "run":
        stages = ORDER if a[1:] == ["all"] else a[1:]
        bad = [s for s in stages if s not in STAGES]
        if bad:
            raise SystemExit(f"unknown stage(s) {bad}; choose from {ORDER} or 'all'")
        run(stages, jobs)
    else:
        print(__doc__)
