"""Run beside run.py. Compare goal locations without changing the maze file."""
import csv
from pathlib import Path
from statistics import mean
from run import METHODS, Maze, optimal_actions, convergence

def measure(maze, oracle, method, seed):
    agent = METHODS[method](seed, 10)
    state = maze.start
    seen = set()
    flags = bytearray()
    first_goal = coverage = None
    for step in range(1, 10001):
        action = agent.act(state)
        flags.append(action in oracle[state])
        dest, reward, reset = maze.step(state, action)
        if reward and first_goal is None:
            first_goal = step
        seen.add((state, action))
        if coverage is None and len(seen) == len(maze.cells)*4:
            coverage = step
        agent.observe(state, action, reward, dest)
        state = maze.start if reset else dest
    return dict(method=method, seed=seed, first_goal=first_goal,
                all_pairs=coverage, convergence=convergence(flags))

def main():
    rows = []
    for case in ('submitted', 'bottom_right'):
        layout = Maze(117)
        if case == 'bottom_right':
            layout.goal = layout.cells.index((len(layout.rows)-1,len(layout.rows[0])-1))
        oracle = optimal_actions(layout)
        for method in METHODS:
            group = []
            for seed in range(20):
                maze = Maze(117)
                maze.goal = layout.goal
                row = dict(case=case, **measure(maze, oracle, method, seed))
                group.append(row)
                rows.append(row)
            print(case, method, flush=True)
            for key in ('first_goal','all_pairs','convergence'):
                times = [r[key] for r in group if r[key] is not None]
                print(key, mean(times) if times else None, 'observed', len(times), flush=True)
    with Path('diagnostics117.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

if __name__ == '__main__':
    main()
