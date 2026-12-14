"""Resumable, self-balancing driver of the external-validation benchmark.

Each worker repeatedly claims the next unclaimed (protocol, dataset) pair through an atomic lock file, runs
scripts/benchmark.py for the test years of that pair that have no results yet, and moves on; the workers
therefore never write to the same result file and share the work evenly. An interrupted run is resumed by
starting the workers again with --reset (which removes stale lock files left by killed workers).

Usage: python scripts/run_external.py <n_workers> [--reset] [--protocols operational,conditional]
       (starts n_workers processes and waits for them)
       python scripts/run_external.py --worker [--protocols ...]    (one worker; used internally)
"""
import os
import subprocess
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import EXTERNAL, DATASETS  # noqa: E402

LOCKS = ROOT / "results/external/locks"
args = sys.argv[1:]
protocols = ["operational", "conditional"]
if "--protocols" in args:
    protocols = args[args.index("--protocols") + 1].split(",")


def done_years(p, d):
    f = ROOT / f"results/external/benchmark/{p}/metrics_{d}.csv"
    if not f.exists():
        return set()
    M = pd.read_csv(f)
    return set(M.loc[M.model == "Naive VQ-GAM", "test_year"])       # last model written for a block


def worker():
    LOCKS.mkdir(parents=True, exist_ok=True)
    for p in protocols:
        for d in EXTERNAL:
            todo = [y for y in DATASETS[d][1] if y not in done_years(p, d)]
            if not todo:
                continue
            try:
                fd = os.open(LOCKS / f"{p}_{d}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
            except FileExistsError:
                continue
            for y in todo:
                print(f"--> {p} {d} {y}", flush=True)
                subprocess.run([sys.executable, str(ROOT / "scripts/benchmark.py"), p, d, "--years", str(y)],
                               check=True)
            (LOCKS / f"{p}_{d}.lock").unlink(missing_ok=True)


if __name__ == "__main__":
    if "--worker" in args:
        worker()
    else:
        n = int(args[0]) if args and args[0].isdigit() else 2
        if "--reset" in args and LOCKS.exists():
            for f in LOCKS.glob("*.lock"):
                f.unlink()
        cmd = [sys.executable, __file__, "--worker", "--protocols", ",".join(protocols)]
        procs = [subprocess.Popen(cmd) for _ in range(n)]
        codes = [pr.wait() for pr in procs]
        if any(codes):
            raise SystemExit(f"worker exit codes {codes}")
