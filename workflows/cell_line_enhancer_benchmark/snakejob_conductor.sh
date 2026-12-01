#!/bin/bash
# From workflows/cell_line_enhancer_benchmark, run
# mkdir -p job_logs
# sbatch snakejob_conductor.sh

#SBATCH --output job_logs/snakejob_conductor_%j.log
#SBATCH --error  job_logs/snakejob_conductor_%j.err
#SBATCH --job-name=dna-craft-cellline
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --comment="skip_dcgm"
#SBATCH --mem=128G
#SBATCH --mail-type=end

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")}"
mkdir -p job_logs

echo "======================"
echo "submit dir : ${SLURM_SUBMIT_DIR:-$PWD}"
echo "job name   : ${SLURM_JOB_NAME:-n/a}"
echo "partition  : ${SLURM_JOB_PARTITION:-n/a}"
echo "job id     : ${SLURM_JOB_ID:-n/a}"
echo "nodes      : ${SLURM_JOB_NUM_NODES:-n/a} (${SLURM_NODELIST:-n/a})"
echo "cpus/node  : ${SLURM_CPUS_ON_NODE:-n/a}"
echo "workdir    : $PWD"
echo "======================"

# *** setup environment ***
CONDA_PATH=$(conda info --base)
source "${CONDA_PATH}/etc/profile.d/conda.sh"
conda activate snakemake

# *** start the workflow ***
date

snakemake --use-conda --cores "${SLURM_CPUS_PER_TASK:-16}" --jobs 1

date
