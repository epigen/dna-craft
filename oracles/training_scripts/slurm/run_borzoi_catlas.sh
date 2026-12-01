#!/bin/bash
#SBATCH --get-user-env
#SBATCH --output logs/borzoi_catlas_%j.log
#SBATCH --error  logs/borzoi_catlas_%j.err
#SBATCH --job-name bz_catlas
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH -t 24:00:00
#SBATCH --mem=96G
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100hgx:1
#SBATCH --cpus-per-task=8
#SBATCH -N 1
#SBATCH --open-mode=append
#SBATCH --comment="skip_dcgm"

set -eo pipefail  
HERE=${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}
REPO=$(cd "$HERE/../../.." && pwd)
TRAIN=$REPO/oracles/training_scripts
WEIGHTS=$REPO/oracles/architectures/pretrained_weights
cd "$REPO"
CONDA_PATH=$(conda info --base)
source "${CONDA_PATH}/etc/profile.d/conda.sh"
conda activate mdlmv3
echo "=== Python: $(which python) ==="
python --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

date

python -u "$TRAIN/train_borzoi_catlas.py" --split eval --batch-size 2048 --epochs 15
date

