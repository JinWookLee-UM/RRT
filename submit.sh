#!/bin/bash
#SBATCH --job-name=rrt_sim
#SBATCH --array=1-200
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --account=stats_dept1
#SBATCH --output=logs/%x_%A_%a.out

module load python3.11-anaconda
source ~/.bashrc
conda activate selinf


export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p results_main2
cd results_main2
python ../run_simulation.py

