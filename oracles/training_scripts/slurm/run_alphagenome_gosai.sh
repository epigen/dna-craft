#!/bin/bash
#SBATCH --get-user-env
#SBATCH --output logs/alphagenome_oracle_%j.log
#SBATCH --error  logs/alphagenome_oracle_%j.err
#SBATCH --job-name ag_oracle
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH -t 24:00:00
#SBATCH --mem=96G
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100pcie:1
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
conda activate alphagenome_v312
echo "=== Python: $(which python) ==="
python --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader


if [ ! -f "$WEIGHTS/model_fold_0.safetensors" ]; then
    echo "Downloading the AlphaGenome trunk weights..."
    python "$WEIGHTS/download_alphagenome_weights.py"
fi

date

python -u "$TRAIN/train_alphagenome_gosai.py" --strategy probe --name design
python -u "$TRAIN/train_alphagenome_gosai.py" --strategy probe --name eval

python -u "$TRAIN/train_alphagenome_gosai.py" --strategy full  --name design
python -u "$TRAIN/train_alphagenome_gosai.py" --strategy full  --name eval
date

echo "All AlphaGenome Gosai oracle runs complete."
