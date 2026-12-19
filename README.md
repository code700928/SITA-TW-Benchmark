# SITA-TW benchmark and reproducibility package

This repository contains the public data and the three implementations needed to reproduce the B&P, MRBCH, and supervised imitation-learning components of the accompanying SITA-TW study.

## Contents

- `data/benchmark60/`: the 60 benchmark instances in MATLAB v7.3 format and a relative-path manifest.
- `data/training200/`: the 200-instance imitation-learning pool. Each NPZ file stores one `case` dictionary.
- `solutions/`: one known feasible objective and one relaxation upper bound for every one of the 260 instances, together with an explicit `proven_optimal` flag.
- `code/branch_and_price/`: the B&P implementation and the 60-case runner.
- `code/mrbch/`: the deterministic MRBCH implementation and the 60-case runner.
- `code/imitation_learning/`: the tensorized HGNN imitation-learning implementation and training entry point.

The release intentionally does not contain KCEA, DRL, Gurobi-baseline, or other comparison-algorithm result files.

## Solution and bound files

`solutions/known_solutions_and_bounds_260.csv` is the combined index. The two collection-specific CSV files retain more identifiers, and `solutions/training200_selected_quads.jsonl` gives the zero-based selected-quad indices used as imitation labels.

The term `known_solution_objective` means the recorded feasible incumbent. It is a certified optimum only when `proven_optimal=1`. The `relaxation_upper_bound` column is retained for every instance so uncertified records are not presented as exact optima.

## B&P

Install the dependencies in `code/branch_and_price/requirements.txt`, then run from the repository root:

```bash
python code/branch_and_price/run_branch_price_60.py \
  --manifest data/benchmark60/manifest.csv \
  --output-dir results/branch_and_price \
  --repeats 1 --time-limit 600 --node-workers 2 --torch-threads 6
```

The runner is resumable: completed case/repeat pairs in its JSONL checkpoint are skipped.

## MRBCH

In MATLAB, with the repository root as the current folder, run:

```matlab
addpath('code/mrbch');
run_mrbch_60('Repeats', 25);
```

The runner records 25 executions per instance, matching the paper's evaluation
protocol. The default run produces 1,500 CSV rows, with a `Repeat` column. The
packaged MRBCH implementation is deterministic, so repeated executions return
the same objective.

## Imitation learning

Install `code/imitation_learning/requirements.txt`. The public training files preserve the normalized feature configuration used for the reported HGNN--SL model; the later exploratory conflict-degree feature is not included.

An example command using the 200 individual training cases is:

```bash
python code/imitation_learning/train_imitation.py \
  --case-root data/training200/cases \
  --outdir checkpoints/hgnn_sl \
  --epochs 20 --validation-cases 20 \
  --states-per-case 3 \
  --feature-variant normalized_resource_no_interval \
  --decoder greedy --device cuda --no-rerun-mrbch
```

Training samples three independently drawn random unordered prefixes per case
per epoch. It uses Adam with learning rate `2e-4` and weight decay `1e-5`.

The NPZ cases already contain the teacher vector `y`, the teacher objective, the relaxation upper bound, and the optimality-certificate flag. No external comparison-algorithm result file is needed for training.

## Integrity

The two manifests contain a SHA-256 digest for every instance file. Run the packaged validator before publishing or after downloading:

```bash
python validate_release.py
```

All paths inside the manifests are relative; no machine-specific source path is retained.
