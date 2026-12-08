"""Run the study from the repository root with Python 3.12."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

# Small per-chain linear algebra runs independently across worker processes.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

from src.data import ROOT, read_infinito
from src.experiment import DEMO, SPECS, SYNTHETIC, run_experiment, sensitivity, simulation_budget, synthetic
from src.types import Budget


def dispatch(task):
    return run_experiment(*task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("demo", "study", "full"), default="study")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data", type=Path, help="Local copy of the checksum-pinned upstream dataset")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    from src.report import write_report
    config = json.loads((ROOT / "config" / f"{args.profile}.json").read_text(encoding="utf-8"))
    budget = Budget(**config["budget"])
    seeds = config["seeds"]
    network = read_infinito(args.data)
    names = DEMO if args.profile == "demo" else tuple(SPECS)
    tasks = [(network, "infinito", s, budget, names, s == seeds[0]) for s in seeds]
    for index, scenario in enumerate(("additive", "ame", "sbm", "ergm"), 1):
        for rep in range(1, config["simulation_reps"] + 1):
            seed = 83000 + 100 * index + rep
            tasks.append((synthetic(scenario, rep, seed), scenario, seed, simulation_budget(budget), SYNTHETIC, False))
    if args.jobs == 1:
        results = list(map(dispatch, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            results = list(executor.map(dispatch, tasks))
    supplemental = ([], [])
    if args.profile != "demo":
        print("Longer AME chains on the first split", flush=True)
        supplemental = sensitivity(network, seeds[0], budget)
    output = args.output or (ROOT / "results" if args.profile == "study" else ROOT / "results" / args.profile)
    write_report(output, network, results, supplemental, args.profile, config)


if __name__ == "__main__":
    main()

