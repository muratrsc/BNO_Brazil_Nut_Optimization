#!/bin/bash
# Rebuilds every table, statistical test and figure of the paper from the stored raw results.
# (The experiments themselves are rerun with the run_* scripts; see README.md.)
set -e
cd "$(dirname "$0")"
export MPLBACKEND=Agg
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
python cec2022/negentropy_decomposition.py summary
python cec2022/dimension_check.py summary
python cec2022/residual_rule.py
python cec2022/entropy_generality.py --summary
python cec2022/entropy_generality_fig.py
python cec2022/tg_dynamics.py --summary
python cec2022/tg_figure.py
python cec2022/sensitivity.py --summary
python lennard_jones/lj_analysis.py --censored
python manuscript/gen_tables.py
python manuscript/make_figures.py
python lennard_jones/lj_figures.py
echo "done"
