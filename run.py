"""Run from this directory with python run.py."""
from pathlib import Path
import argparse
import csv
from statistics import mean, stdev
from replication.maze import Maze

from replication.evaluation import convergence, optimal_actions
from replication.agents import RandomDyna, PrioritizedSweeping
 
ROOT = Path(__file__).resolve().parent

ORIGINAL = {15: {"PS": 150, "Dyna-opt*": 300},
            117: {"PS": 1200, "Dyna-opt*": 900}}
METHODS = {"PS": PrioritizedSweeping, "Dyna-opt*": RandomDyna}


def trial(label, method, seed, steps, budget, oracle=None):
    maze = Maze(label)
    if oracle is None:
        oracle = optimal_actions(maze)
    agent = METHODS[method](seed, budget)
    state = maze.start
    flags = bytearray()
    costs = [0]

    # Only real actions are scored. Planning stays inside observe().
    for _ in range(steps):
        a = agent.act(state)
        flags.append(a in oracle[state])
        dest, reward, reset = maze.step(state, a)
        agent.observe(state, a, reward, dest)
        costs.append(agent.backups)
        state = maze.start if reset else dest

    # Evaluate after the full run so later failures count.
    n = convergence(flags)
    return dict(maze=label, cells=len(maze.cells), method=method, seed=seed,
                steps=steps, budget=budget, interactions=n,
                backups_at_convergence=costs[n] if n is not None else None,
                total_backups=agent.backups, final_window_optimal=sum(flags[-1000:])), flags


def write(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--out", type=Path, default=ROOT/'results')
    args = parser.parse_args()
    if min(args.seeds, args.budget) < 1 or args.steps < 1000:
        parser.error("Use positive seeds and budget and at least 1000 steps")
    args.out.mkdir(exist_ok=True, parents=True)
    runs, summary = [], []
    with (args.out/'actions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['maze','method','seed','optimal_flags'])
        for label in ORIGINAL:
            oracle = optimal_actions(Maze(label))
            for method in METHODS:
                times = []
                for seed in range(args.seeds):
                    row, flags = trial(label, method, seed, args.steps, args.budget, oracle)
                    runs.append(row)
                    writer.writerow([label, method, seed, ''.join(map(str, flags))])
                    if row['interactions'] is not None:
                        times.append(row['interactions'])
                result = dict(maze=label, method=method, paper_beta10=ORIGINAL[label][method],
                              budget=args.budget, steps=args.steps, runs=args.seeds,
                              mean=round(mean(times), 2) if times else None,
                              sample_sd=round(stdev(times), 2) if len(times)>1 else None,
                              failed=args.seeds-len(times))
                print(result, flush=True)
                summary.append(result)
    write(args.out/'runs.csv', runs)
    write(args.out/'summary.csv', summary)


if __name__ == '__main__':
    main()