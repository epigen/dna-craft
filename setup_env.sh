#!/usr/bin/env bash
# Source from any directory: source /path/to/dna-craft/setup_env.sh
_dna_conda_base="$(conda info --base)"
source "${_dna_conda_base}/etc/profile.d/conda.sh"
conda activate dna-craft || return
_dna_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export HYDRA_FULL_ERROR=1
export PYTHONPATH="${_dna_repo_root}${PYTHONPATH:+:${PYTHONPATH}}"
unset _dna_conda_base _dna_repo_root
