# Brazil Nut Optimization (BNO)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24715471.svg)](https://doi.org/10.5281/zenodo.24715471)

Source code, raw results and analysis scripts for the paper

> M. Ruhlusaraç, *Coarse-Grained Entropy of Rank-Based Population Dynamics: A Parameter-Free Model
> and Its Limits* (submitted).

The paper asks which value the Shannon entropy of a finite population should take. A mixture of
Gaussian survivors and uniform members, passed through the plug-in estimator with its finite-sample
bias, predicts the coordinate-wise entropy from the marginal spreads alone, without fitted
parameters. The model is tested on four population algorithms: Brazil Nut Optimization (BNO),
differential evolution, particle swarm optimization and a real-coded genetic algorithm. For BNO, a
dilation symmetry also gives the rate at which the population contracts and its entropy falls.

BNO, the main test system, is a population-based metaheuristic for bound-constrained continuous
optimisation. The names of its operators come from granular segregation in a vertically shaken bed:

- percolation along a fabric tensor (the sample covariance of the best members)
- a ratchet
- an effective mass
- a segregation drift
- convection
- an intruder step
- renewal of the worst members

This repository contains everything needed to reproduce every table and figure of the paper:

- the algorithm and the six competitors
- vectorised implementations of the official CEC 2022 and CEC 2017 suites
- the entropy, generality and cooling-law analyses of the population
- the Lennard-Jones cluster study
- the raw result of every run (30 runs per algorithm, function and dimension)
- the scripts that turn the raw results into tables, tests and figures

Results are bit-for-bit reproducible. Every run uses a fixed seed per (function, dimension, run),
shared by all algorithms. Rerunning a stored run gives exactly the stored value.

## Installation

Python 3.13 was used (Python ≥ 3.10 should work).

```bash
pip install -r requirements.txt
```

## Repository layout

```
bno.py                      BNO algorithm (class BNO); run directly for a demo on classical test functions
stats_extra.py              bootstrap means, Vargha-Delaney A12, Holm-corrected pairwise tests, LJ success tests (CMH, Fisher)
paired_check.py             check that common random numbers do not induce dependence between paired runs
paired_check.csv
multiplicity.py             Holm and Benjamini-Hochberg correction of the per-function tests -> multiplicity.csv

cec2022/
  algorithms.py             BNO wrapper and competitors: PSO, GWO, GSA, DE/rand/1/bin, L-SHADE, IPOP-CMA-ES (pycma)
  cec2022_vec.py            CEC 2022 suite, vectorised, following the official code (self-test: python cec2022_vec.py)
  cec2022_opfunu.py         the opfunu 1.0.1 variant of the suite (only for the comparison with opfunu; needs opfunu)
  run_cec.py                main experiment, D = 10 and 20                    -> results/runs.jsonl
  stats_cec.py              tables, Wilcoxon rank-sum, Friedman, convergence  -> results/table_*, wilcoxon_*, friedman_*
  ablation.py               operator ablation, D = 10                         -> results/ablation_*
  sensitivity.py            one-at-a-time parameter sensitivity               -> results/sensitivity_*
  entropy_analysis.py       population entropy and diversity                  -> results/entropy_D10.*
  entropy_analysis2.py      entropy vs renewal rate k, segregation drift      -> results/entropy2_D10.*, entropy_k_*, segregation_*
  entropy_theory.py         first (diversity-based) test of the entropy model -> results/entropy_theory*
  entropy_analysis3.py      information-theoretic analysis, all functions: histogram entropies (B = 25, 50, 100),
                            Miller-Madow correction, mixture-model prediction, kNN entropy, Gaussian entropy,
                            total correlation, cluster counts           -> results/entropy3_*
  negentropy_check.py       direct test of Proposition 1: model error against the negentropy of the survivors
                                                                              -> results/negentropy_check.csv
  entropy_figures3.py       figure of the information-theoretic analysis      -> results/entropy3_D10.png
  timing_check.py           run times in a single process with single-threaded BLAS -> results/timing_check.csv
  entropy_generality.py     the entropy model applied unchanged to BNO, DE, PSO and a real-coded GA, with and
                            without random immigrants (2880 runs)          -> results/generality_*
  entropy_generality_fig.py figure of the generality test                  -> results/generality_D10.png
  tg_dynamics.py            granular temperature after every iteration: sphere, rotated ellipsoid, operator
                            variants and CEC 2022 (equation of motion, Proposition 4) -> results/tg_*
  tg_symmetry.py            Proposition 4 for DE, GA and PSO: dilation symmetry and decay law -> results/tg_symmetry.csv,
                            tg_decay_other.csv
  negentropy_decomposition.py  error of the entropy model split into negentropy at bin resolution, lost resolution
                            and estimator bias -> results/negentropy_decomposition*.csv
  dimension_check.py        coincidence threshold and entropy model for D = 10-50, N = 60-240
                            -> results/joint_threshold.csv, dimension_check.csv
  residual_rule.py          reliability of the residual H - H_pred as a warning signal -> results/residual_rule.csv
  tg_figure.py              figure of the cooling law                        -> results/tg_D10.png
  component_study.py        factorial study of percolation x convection and two variants, D = 10, 20
                                                                              -> results/component_*
  CEC2022/C-Code/input_data official CEC 2022 shift, rotation and shuffle data (see Third-party material)

cec2017/
  cec2017_vec.py            CEC 2017 suite (F1, F3-F30), vectorised
  cec17/                    function code from cec2017-py (D. Tilley, MIT licence), with a loader for the official data
  official/input_data       official CEC 2017 input data (see Third-party material)
  run_cec17.py              experiment, D = 10 and 30                         -> results/runs.jsonl

lennard_jones/
  run_lj.py                 LJ clusters, direct search on raw energies        -> results/lj_runs.jsonl
  run_lj_hybrid.py          LJ clusters with L-BFGS-B descent (memetic)       -> results/lj_hybrid_runs.jsonl
  lj_analysis.py            time to success (Kaplan-Meier, RMST, log-rank), inherent-structure dynamics
  lj_figures.py             LJ figures                                        -> manuscript/fig_lj_*.png

manuscript/
  gen_tables.py             writes the paper's tables from the results        -> manuscript/gen_*.txt
  make_figures.py           flowchart and LJ success figure                   -> manuscript/fig_*.png
```

Raw results are stored as JSON lines: one record per run, with the final error, the number of
evaluations, the wall-clock time and the convergence curve.

## Reproducing the paper

### Tables, tests and figures from the stored raw results (a few minutes)

```bash
python cec2022/stats_cec.py --dims 10 20
python cec2022/stats_cec.py --dims 10 30 --res cec2017/results
python stats_extra.py
python paired_check.py
python multiplicity.py
python cec2022/ablation.py --summary
python cec2022/component_study.py --summary
python cec2022/entropy_analysis3.py --summary
python cec2022/entropy_figures3.py
python cec2022/negentropy_check.py
python cec2022/entropy_generality.py --summary
python cec2022/entropy_generality_fig.py
python cec2022/tg_dynamics.py --summary
python cec2022/tg_figure.py
python cec2022/sensitivity.py --summary
python lennard_jones/lj_analysis.py --censored
python manuscript/gen_tables.py
python manuscript/make_figures.py
python lennard_jones/lj_figures.py
```

`reproduce.sh` runs these commands in order.

### Where each table and figure comes from

The files `gen_*.txt` are in `manuscript/` and are all written by `gen_tables.py` from the output of the
scripts in the last column. Table, equation and section numbers inside these files (e.g. "Table 107" or
"Eq. (21)") are internal labels that are renumbered when the paper is typeset; the first column gives
the final numbers. S, A and B refer to the Supplementary Materials.

| In the paper | File | Data from |
|---|---|---|
| Table 2 | `gen_entropy_k.txt` | `entropy_analysis2.py` |
| Table 3 | `gen_generality.txt` | `entropy_generality.py` |
| Section 4.3, negentropy test | `cec2022/results/negentropy_check.csv` | `negentropy_check.py` |
| Figure 1 | `cec2022/results/entropy3_D10.png` | `entropy_figures3.py` |
| Figure 2 | `cec2022/results/generality_D10.png` | `entropy_generality_fig.py` |
| Figure 3 | `cec2022/results/tg_D10.png` | `tg_figure.py` |
| Table S2 | `gen_entropy_model.txt` | `entropy_analysis3.py` |
| Table S3 | `gen_generality_fun.txt` | `entropy_generality.py` |
| Table S4 | `gen_segregation.txt` | `entropy_analysis2.py` |
| Table 4 | `negentropy_decomposition_bins.csv` | `negentropy_decomposition.py` |
| Table 5 | `dimension_check.csv` | `dimension_check.py` |
| Table 6 (limits) | `residual_rule.csv` | `residual_rule.py` |
| Tables S5, S6 | `gen_tg.txt`, `gen_tg_cec.txt` | `tg_dynamics.py`; last six rows of Table S5: `tg_symmetry.py` |
| Table S9, Figure S4 | printed / `results/bno_convergence.png` | `bno.py` |
| Tables S10–S12 | `gen_cec10.txt`, `gen_cec20.txt`, `gen_friedman.txt` | `run_cec.py`, `stats_cec.py`, `stats_extra.py` |
| Table S13 | `gen_multiplicity.txt` | `multiplicity.py` |
| Table S14 | `gen_runtime.txt` | `run_cec.py`, `timing_check.py` |
| Table S15 | `gen_cec17.txt` | `run_cec17.py`, `stats_cec.py`, `stats_extra.py` |
| Table S16 | `gen_ablation.txt` | `ablation.py` |
| Table S17 | `gen_component.txt` | `component_study.py` |
| Table S18 | `gen_sensitivity.txt` | `sensitivity.py` |
| Tables S19–S21 | `gen_ljraw.txt`, `gen_ljhyb.txt`, `gen_ljtts.txt` | `run_lj.py`, `run_lj_hybrid.py`, `lj_analysis.py` |
| Figure S1 | `manuscript/fig_flowchart.png` | `make_figures.py` |
| Figure S2 | `cec2022/results/entropy_k_D10.png` | `entropy_analysis2.py` |
| Figure S3 | `cec2022/results/segregation_D10.png` | `entropy_analysis2.py` |
| Figures S5, S6 | `cec2022/results/convergence_D10.png`, `convergence_D20.png` | `stats_cec.py` |
| Figures S7–S10 | `manuscript/fig_lj_*.png` | `make_figures.py`, `lj_figures.py` |
| Tables A.1, A.2 | `gen_cec17_10.txt`, `gen_cec17_30.txt` | `run_cec17.py`, `stats_cec.py` |
| Tables B.1–B.4 | `gen_a12_1.txt` … `gen_a12_4.txt` | `stats_extra.py` |

### Rerunning the experiments

The run scripts append to `results/*.jsonl` and skip runs that are already stored. To rerun from
scratch, move the corresponding `results` folder away first. `--workers` sets the number of
parallel processes (default 4).

| Command | What it reproduces | Time with 4 workers* |
|---|---|---|
| `python cec2022/run_cec.py --dims 10` | CEC 2022, D = 10 | ≈ 1 h |
| `python cec2022/run_cec.py --dims 20` | CEC 2022, D = 20 | ≈ 4 h |
| `python cec2022/ablation.py` | ablation study | ≈ 10 min |
| `python cec2022/sensitivity.py` | sensitivity analysis | several hours |
| `python cec2022/entropy_analysis2.py` | entropy and segregation analysis | ≈ 5 min |
| `python cec2022/entropy_theory.py` | entropy theory test | minutes |
| `python cec2022/entropy_analysis3.py` | information-theoretic analysis (720 runs) | ≈ 15 min |
| `python cec2022/component_study.py` | component study (2880 runs) | ≈ 1 h |
| `python cec2022/entropy_generality.py` | entropy model on BNO, DE, PSO and GA (2880 runs) | ≈ 17 min |
| `python cec2022/tg_dynamics.py` | cooling law of the granular temperature (1350 runs) | ≈ 8 min |
| `python cec2022/negentropy_decomposition.py runs`, then `summary` | decomposition of the model error (480 runs) | ≈ 6 min |
| `python cec2022/dimension_check.py threshold`, `runs`, `summary` | dimension and population size (1280 runs) | ≈ 20 min |
| `python cec2022/tg_symmetry.py` | dilation symmetry and decay law of the four algorithms (Section S3.4) | ≈ 3 min |
| `python cec2017/run_cec17.py --dims 10` | CEC 2017, D = 10 | ≈ 1 h |
| `python cec2017/run_cec17.py --dims 30` | CEC 2017, D = 30 | ≈ 4 h |
| `python lennard_jones/run_lj.py` | LJ, raw energies | several hours |
| `python lennard_jones/run_lj_hybrid.py` | LJ with local descent | several hours |
| `python lennard_jones/lj_analysis.py --dynamics` | inherent-structure dynamics | several hours |

\*Measured on a four-core Intel Core i5-7500 with four runs in parallel; `timing_check.py` repeats a subset of the runs in a single process with single-threaded linear algebra.

A single run can be repeated and checked against the stored value, for example:

```python
# inside cec2022/
import run_cec
print(run_cec.run_one(("BNO", 6, 10, 3))["error"])   # 0.0019775667649355455, as in results/runs.jsonl
```

## Using BNO on your own problem

```python
import numpy as np
from bno import BNO

def sphere(x):
    return float(np.sum(x ** 2))

opt = BNO(obj_func=sphere, dim=10, lb=-100, ub=100, N=120, T=None, max_nfe=100_000, seed=0,
          V0=1.2, gamma=3.0, eta=0.25, alpha=0.60, k=0.20, beta=2.0)
x_best, f_best, history = opt.optimize()
```

The parameters above are the setting used in all experiments of the paper (`BNO_PARAMS` in
`cec2022/algorithms.py`). See the docstring of `BNO` for the meaning of every parameter.

## Third-party material

- **cec2017/cec17/**: from [cec2017-py](https://github.com/tilleyd/cec2017-py) by D. Tilley,
  MIT licence (`cec2017/cec17/LICENSE-cec2017-py.txt`). The data loader in `transforms.py` was
  replaced by one that reads the official input files. Nine departures from the official C code
  were corrected; they are listed in the Supplementary Materials (Section S4.1).
- **cec2017/official/input_data** and **cec2022/CEC2022/C-Code/input_data**: the input data
  (shift vectors, rotation matrices and shuffle permutations) distributed with the official
  competition code of the IEEE CEC 2017 and CEC 2022 single-objective bound-constrained
  competitions (P. N. Suganthan and co-authors). They are redistributed unchanged so that the
  experiments can be run as they are. The official C, MATLAB and Python code is not included; it is
  available from the organisers' repository (https://github.com/P-N-Suganthan). The self-test in
  `cec2022_vec.py` expects the official Python port in `../Python-CEC2022/Python/` relative to the
  repository root.
- **IPOP-CMA-ES** uses [pycma](https://github.com/CMA-ES/pycma) 4.5.0.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`; the reference will be updated on
publication) and the archived code and data: M. Ruhlusaraç, *Brazil Nut Optimization (BNO): code and
data*, Zenodo, 2026, https://doi.org/10.5281/zenodo.24715471 (all versions).

## Licence

The code of this repository is released under the MIT licence (`LICENSE`). Third-party material
keeps its own licence, as listed above.
