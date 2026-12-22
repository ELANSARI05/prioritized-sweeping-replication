# Prioritized Sweeping and sample efficiency

Mouad El Ansari and Elghali Benjelloun · UM6P College of Computing

We tested whether the same method wins in two deterministic mazes from [Moore and Atkeson (1993), Table 2](https://doi.org/10.1007/BF00993104). The paper reports that Prioritized Sweeping (PS) needs fewer real moves in maze 15 and Dyna-opt needs fewer in maze 117.

## Reproduce the results

Run these commands from the repository root. Python 3.12 was tested. The experiments use only the standard library.

```sh
python -m unittest discover -v
python run.py --out reproduced
python diagnose117.py
```

The first experiment writes per-run results, summary statistics and action scores to `reproduced/`. Compare them with `results/`. The last command regenerates `diagnostics117.csv` in the repository root for both goal positions.

## Main comparison

Both agents start with empty models. Each gets up to ten state-value updates per real action, including an update of the state just left. PS prioritizes states that lead to a changed state. Dyna-opt\* samples previously encountered states at random. Both use the same greedy value update and optimistic estimates for untried actions. The paper used Dyna-PI with optimism. Our simplified Dyna-opt\* allows a comparison of planning order, so this is a partial replication.

| Maze | Paper PS | Paper Dyna-opt | Our PS | Our Dyna-opt\* |
|---|---:|---:|---:|---:|
| 15 | 150 | 300 | 73.45 ± 8.98 | 229.70 ± 8.80 |
| 117 | 1,200 | 900 | 1,452.40 ± 29.70 | 2,981.40 ± 96.28 |

Lower is better. Our figures are mean real moves ± sample standard deviation over seeds 0–19. All 80 main runs passed. We reproduced the ranking in maze 15 only.

Each run lasts 10,000 real actions. An independent evaluator uses value iteration on the complete maze and accepts all tied optimal actions. The score counts moves before the first 1,000-action window from which every remaining full window contains at least 980 optimal actions. The window advances one move at a time. Failed runs are counted separately and excluded from the mean.

We use the paper's maze labels. Our maze 15 contains 16 accessible cells including the goal. In maze 117 we assumed the goal was one cell from the right edge on the bottom row. Moving it to the bottom-right corner kept the same winner. About 90% of the mean gap arose after each agent had tried all 468 state–action pairs. This tells us when the gap arose, while the reason for the disagreement with the paper remains open.

## Planning budgets

For the budget chart, run the following from PowerShell and read the two maze 117 rows in each summary.csv.

```powershell
foreach ($b in 1,2,5,10,20,50,100) {
    python run.py --budget $b --out "reproduced/budget-$b"
}
```

The paper_beta10 column always refers to the published budget of 10. At two updates PS passed 20 of 20 runs and Dyna-opt\* passed none. At 10 and 100 updates PS used about 51% and 25% fewer real moves, respectively.
