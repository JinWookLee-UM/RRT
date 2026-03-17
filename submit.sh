#!/bin/bash
#SBATCH --job-name=rrt_sim
#SBATCH --array=1-40
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --account=stats_dept1

module load python3.11-anaconda
source ~/.bashrc
conda activate selinf


export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python run_simulation.py
