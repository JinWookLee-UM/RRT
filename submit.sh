#!/bin/bash
#SBATCH --job-name=rrt_sim
#SBATCH --array=1-300
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --account=slurm_account_name       

module load python3.11-anaconda
source ~/.bashrc
conda activate selinf # any environment with required packages installed

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p results
cd results
python ../run_simulation.py

