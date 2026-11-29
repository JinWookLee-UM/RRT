# Split-Level Inference in Randomized Regression Trees

Code for thesis *Split-Level Inference in Randomized Regression Trees with an Application to Mitigating Bias in MDI* (Jin Wook Lee, University of Michigan, 2026).

## Files

- `rrtree.py`: Randomized regression tree and randomized forest with conditional p-values for each split
- `utils.py`: Helper functions for computing p-values and generating thesis figures and tables 
- `baselines.py`: Standard MDI baseline (scikit-learn)
- `run_simulation.py`: Generating simulation data, $\tau^\ast$ search and main simulation
- `submit.sh`: Slurm job script
- `aggregate.py`: Aggregates results over replications 
- `thesis_figures.ipynb`: Thesis figures and tables

## Running

Main simulation: `sbatch --array=1-300 submit.sh` (tasks 1–100: null setting, 101–200: Setting A, 201–300: Setting B).

$\tau^\ast$ search: Uncomment $\tau^\ast$ block in `run_simulation.py`. Run each setting with tasks 1–50. Use separate results folder for each setting (change `results` in `submit.sh`).

Run `aggregate.py` in each results folder.

## Acknowledgments

`TreeNode` and constructing the tree recursively in `rrtree.py` are adapted from `CART.py` in [SI-CART](https://github.com/yiling-h/SI-CART)(MIT License, © 2024 Yiling Huang).
