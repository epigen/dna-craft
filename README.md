# DNA-CRAFT

Code and benchmarks for [*Designing Cell-Type-Specific Regulatory DNA with Guided Discrete Diffusion*](https://arxiv.org/abs/2604.20488) (Awasthi et al., 2026).

DNA-CRAFT (**DNA Cis-Regulatory Architecture & Function Tuner**) designs cell-type-specific regulatory DNA by pairing a regulatory-class-conditioned masked diffusion model with Monte Carlo tree search and an oracle-guided specificity objective that penalizes off-target activity.

- **Paper:** [arXiv](https://arxiv.org/abs/2604.20488)
- **NeurIPS 2026 poster:** [Project page](https://neurips.cc/virtual/2026/loc/sydney/poster/155302)
- **Model checkpoints:** [BockLab/dna-craft](https://huggingface.co/BockLab/dna-craft)
- **Datasets:** [BockLab/dna-craft-data](https://huggingface.co/datasets/BockLab/dna-craft-data)

Use this repository to:

- **Design regulatory sequences** with the pretrained diffusion model and sequence-to-activity oracles.
- **Run the cell-line (Gosai) and immune-cell (CATlas) benchmarks**, including generation, evaluation, and summary tables.
- **Train the diffusion model and oracles** from the provided configurations.

---
## Install

Run the commands below from a Linux machine with Conda and GPU. The environment specification uses Python 3.12, PyTorch 2.5, and the PyTorch CUDA 12.1 runtime.

### 1. CUDA toolkit

Load your toolkit and point `CUDA_HOME` at it, for example:

```bash
export CUDA_HOME=/path/to/cuda-12.2
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CONDA_OVERRIDE_CUDA=12.2   # overrides Conda CUDA detection only
```

### 2. Base environment

```bash
git clone https://github.com/epigen/dna-craft.git
cd dna-craft
conda env create -f envs/dna-craft.yml
conda activate dna-craft
python -m pip install --no-deps --no-build-isolation -e .
source setup_env.sh
```

### 3. CUDA extensions

The Conda environment provides GCC and G++ 12.2 for building the extensions with the external CUDA 12.2 toolkit. [NVIDIA compiler support](https://docs.nvidia.com/cuda/archive/12.2.0/cuda-installation-guide-linux/index.html#host-compiler-support-policy).

```bash
export MAX_JOBS=4
python -m pip install --no-build-isolation causal-conv1d==1.5.0.post8
python -m pip install --no-build-isolation mamba-ssm==2.2.4
python -m pip install --no-build-isolation flash-attn==2.7.4.post1
```

### Snakemake environment

Create a separate `snakemake` environment to run the benchmark workflows:

```bash
conda env create -f envs/snakemake.yml
conda activate snakemake
snakemake --version  # 8.30.0
```
---

## Data and pretrained models

Model checkpoints are hosted at [BockLab/dna-craft](https://huggingface.co/BockLab/dna-craft). Processed publicly available training and benchmark datasets from ENCODE (Moore et al., 2026), Gosai et al. (2024), and CATlas (Zhang et al., 2021), are hosted at [BockLab/dna-craft-data](https://huggingface.co/datasets/BockLab/dna-craft-data).

Run the following from the repository root to download checkpoints and datasets into the expected paths:

```python
from huggingface_hub import snapshot_download

# Diffusion model and oracle checkpoints
snapshot_download(
    repo_id="BockLab/dna-craft",
    local_dir=".",
    allow_patterns=["trained_models/**", "oracles/checkpoints/**"],
)

# ENCODE, Gosai MPRA, and CATlas tables + reference atlas
snapshot_download(
    repo_id="BockLab/dna-craft-data",
    repo_type="dataset",
    local_dir=".",
    allow_patterns=["data/**", "oracles/datasets/**", "workflows/**"],
)
```

AlphaGenome cross-oracle evaluation also requires the upstream fold-0 trunk weights (`model_fold_0.safetensors`):

```bash
python oracles/architectures/pretrained_weights/download_alphagenome_weights.py
```

### Expected directory layout

| Artifact | Path | Used for |
| --- | --- | --- |
| Diffusion checkpoint | `trained_models/2M_cosine_dimamba_lr0.001_bs4096_cfgTrue_type_combined_class/checkpoints/best.ckpt` | Sequence generation and DNA-CRAFT search |
| Oracle checkpoints | `oracles/checkpoints/<architecture>/<dataset>/<split>/` | Design and evaluation (filenames pinned in [`oracles/registry.py`](oracles/registry.py)) |
| Pre-trained AlphaGenome | `oracles/architectures/pretrained_weights/model_fold_0.safetensors` | AlphaGenome evaluation |
| ENCODE table | `data/processed/human_mouse_enhancers_variable_len_class_homologous_splits_combined_classes.csv` | Diffusion training |
| Gosai MPRA tables | `oracles/datasets/gosai/` | Cell-line oracle training and natural references |
| CATlas tables | `oracles/datasets/catlas/` | Immune-cell oracle training |
| CATlas reference atlas | `workflows/immune_cell_type_benchmark/resources/catlas_data.h5ad` | Immune-cell natural references |

Embedding metrics also load Nucleotide Transformer v2 from Hugging Face, and regenerating CATlas natural references uses `hg38` via gReLU/genomepy. Pre-populate these caches before running on offline compute nodes.

For diffusion training, the loader reads `sequence`, `split` (`train`/`valid`/`test`), and `combined_class_label` (`0`: CTCF, `1`: enhancers, `2`: open chromatin, `3`: poised elements, `4`: promoters), right-padding shorter sequences and truncating longer sequences to 350 bp. To use a local copy of the ENCODE table at another path, pass `data.path=/absolute/path/to/data.csv`. See the [dataset](https://huggingface.co/datasets/BockLab/dna-craft-data) for full schemas and original dataset citations.

---

## Use the model

### Load the pretrained diffusion model

Training and inference share `configs_encode/config_encode.yaml`. The helper below composes that configuration with inference settings in memory and loads the downloaded DiMamba checkpoint (5 regulatory classes):

```python
import torch

from config_utils import compose_benchmark_config
from dataloader_encode_CFG import batch_dna_detokenize
from diffusion_encode_update_CFG import Diffusion

checkpoint_path = (
    'trained_models/2M_cosine_dimamba_lr0.001_bs4096_cfgTrue_type_combined_class/'
    'checkpoints/best.ckpt'
)
cfg = compose_benchmark_config(overrides=[
    'guidance.condition=1',
    'guidance.gamma=1.0',
    'model.length=200',
    'sampling.sequence_length=200',
    'sampling.steps=32',
])
cfg.eval.checkpoint_path = checkpoint_path

model = Diffusion(cfg, eval=False).cuda()
checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
model.load_state_dict(checkpoint['state_dict'], strict=True)
model.eval()
```

### Generate regulatory sequences

Generate eight 200-bp sequences conditioned on the enhancers class (`cond=1`):

```python
torch.manual_seed(42)
with torch.no_grad():
    tokens = model._sample(
        num_steps=32,
        eval_sp_size=8,
        cond=1,
        gamma=1.0,
        sequence_length=200,
    )
sequences = batch_dna_detokenize(tokens.cpu().numpy())
print(sequences[0])
```

`cond` selects the regulatory class (`0`: CTCF, `1`: enhancers, `2`: open chromatin, `3`: poised elements, `4`: promoters). `gamma=0.0` runs unconditional sampling, `gamma=1.0` uses class-conditioned predictions, and higher values increase classifier-free guidance. Cell-type specificity comes from the oracle-guided search below.

### Design a cell-line-specific enhancer

Continue from the loaded model to run a DNA-CRAFT search for HepG2 activity while penalizing K562 and SK-N-SH activity:

```python
import lightning as L
from grelu.lightning import LightningModel

from general_mcts_MinGap import MCTS, Node
from oracles.registry import checkpoint as oracle_checkpoint

L.seed_everything(42)
oracle = LightningModel.load_from_checkpoint(
    str(oracle_checkpoint('enformer', 'gosai', 'design')),
    map_location='cpu',
).cuda().eval()
oracle.train_params['logger'] = None

cfg.mcts.num_children = 8
cfg.mcts.num_iter = 32
cfg.mcts.max_seqs = 64
cfg.mcts.sample_prob = 0.25

masked = torch.full((200,), model.mask_index, dtype=torch.long, device='cuda')
root = Node(
    config=cfg,
    tokens={'input_ids': masked, 'attention_mask': torch.ones_like(masked)},
    timestep=0,
)
search = MCTS(
    config=cfg,
    reward_model=oracle,
    on_task_indices=[0],
    off_task_indices=[1, 2],
    max_sequence_length=200,
    mdlm=model,
    target_class=1,
    guidance_scale=1.0,
    child_sampling_method='reward_guided',
    lookahead_pool_size=800,
)
with torch.no_grad():
    candidates = search.forward(root)
best_sequence, scores = max(
    candidates.items(), key=lambda item: item[1]['specificity']
)
print(best_sequence)
print(scores['specificity'])
```

The search maximizes mean ON-target activity minus `logsumexp` of OFF-target activities. For the Gosai oracle, output indices are HepG2 (`0`), K562 (`1`), and SK-N-SH (`2`). The benchmark repeats independent searches and retains the best sequence from each run.

For immune-cell design, swap in the CATlas design oracle (`oracle_checkpoint('enformer', 'catlas', 'design')`) and its target indices: CD8T (`3`), CD4T (`4`), NKT (`5`), NaiveT (`6`), MemoryB (`65`), PlasmaB (`64`), Macrophage (`54`), and Mast (`70`) (see [`design_DNA_CRAFT_specific.py`](workflows/immune_cell_type_benchmark/scripts/design_DNA_CRAFT_specific.py)).

### Score sequences with an evaluation oracle

Load the held-out evaluation checkpoint to predict activity for generated sequences (output order: HepG2, K562, SK-N-SH):

```python
import numpy as np
from grelu.lightning import LightningModel
from oracles.registry import checkpoint as oracle_checkpoint

eval_oracle = LightningModel.load_from_checkpoint(
    str(oracle_checkpoint('enformer', 'gosai', 'eval')),
    map_location='cpu',
).cuda().eval()
eval_oracle.train_params['logger'] = None
predictions = np.asarray(eval_oracle.predict_on_seqs(sequences))
predictions = predictions.reshape(len(sequences), -1)
print(predictions.shape)  # (8, 3)
```
---

## Train the diffusion model

Training uses [`configs_encode/config_encode.yaml`](configs_encode/config_encode.yaml) (DiMamba backbone, cosine noise schedule, combined-class conditioning, learning rate `1e-3`, global batch size 4,096). After downloading the ENCODE table, verify the setup with a short test run on one GPU:

```bash
python main_encode.py \
  trainer.devices=1 \
  loader.global_batch_size=2 \
  loader.eval_global_batch_size=2 \
  loader.num_workers=0 \
  loader.testing=True \
  trainer.max_steps=2 \
  trainer.limit_train_batches=2 \
  trainer.limit_val_batches=2 \
  trainer.val_check_interval=2 \
  trainer.num_sanity_val_steps=0 \
  wandb=null \
  hydra.run.dir=trained_models/test_dimamba
```

Full training run:

```bash
python main_encode.py \
  trainer.devices=1 \
  loader.batch_size=64 \
  loader.global_batch_size=4096 \
  loader.eval_global_batch_size=64 \
  loader.num_workers=4 \
  wandb=null \
  hydra.run.dir=trained_models/encode_dimamba
```
---
## Train the sequence-to-activity oracles

Oracle training supports Enformer, Borzoi, and AlphaGenome on Gosai MPRA (3 cell lines) and CATlas (204 cell types). Sequences are partitioned into non-overlapping `design` and `eval` halves by MMseqs2 clustering so the design and evaluation oracles train on disjoint sets (each validating on the opposite half); `full` Enformer checkpoints use a random 90/10 split. See [`oracles/README.md`](oracles/README.md) for details.

To regenerate the two oracle splits from `gosai_all.csv` or the CATlas atlas (with `hg38`), run:

```bash
python oracles/datasets/gosai/make_splits.py
python oracles/datasets/catlas/make_splits.py
```

Train the Enformer models from the repository root (each script trains the `design`, `eval`, and `full` variants):

```bash
python oracles/training_scripts/train_enformer_gosai.py
python oracles/training_scripts/train_enformer_catlas.py
```

Train the cross-oracle evaluation models (AlphaGenome requires the fold-0 trunk weights):

```bash
python oracles/training_scripts/train_borzoi_gosai.py
python oracles/training_scripts/train_borzoi_catlas.py --split eval
python oracles/training_scripts/train_alphagenome_gosai.py --strategy full --name eval
python oracles/training_scripts/train_alphagenome_catlas.py --strategy full --name eval
```

## Run the paper benchmarks

Two Snakemake workflows cover the cell-line and immune-cell benchmarks:

| Workflow | Targets | Methods configured |
| --- | --- | --- |
| `workflows/cell_line_enhancer_benchmark/` | HepG2, K562, SK-N-SH | SMC, TDS, Ledidi, DNA-CRAFT |
| `workflows/immune_cell_type_benchmark/` | CD8T, CD4T, NKT, NaiveT, MemoryB, PlasmaB, Macrophage, Mast | SMC, TDS, Ledidi, DNA-CRAFT |

Each workflow generates designs, evaluates them against natural references and held-out oracles, and writes consolidated CSV and LaTeX tables (default: 3 replicate seeds × 128 sequences of 200 bp per target and method).

### Run generation and evaluation

Inspect the DAG with `--dry-run`, then run each workflow from its own directory on a GPU node:

```bash
cd workflows/cell_line_enhancer_benchmark
conda activate snakemake
snakemake --use-conda --cores 16 --dry-run
snakemake --use-conda --cores 16 --jobs 1
```

```bash
cd ../immune_cell_type_benchmark
conda activate snakemake
snakemake --use-conda --cores 16 --dry-run
snakemake --use-conda --cores 16 --jobs 1
```

These commands execute jobs sequentially on the allocated node. The Slurm launchers request 16 CPUs, one GPU, and 128 GiB of host memory for the full workflow. Adapt the partition, QoS, GPU type, and time limit to your cluster. From the selected workflow directory, create the log directory before submitting the job.

```bash
mkdir -p job_logs
sbatch snakejob_conductor.sh
```

Submit from the workflow directory so the launcher can use `SLURM_SUBMIT_DIR` to locate its Snakefile and configuration.


### DNA-CRAFT search settings

Default benchmark search parameters configured in the workflow YAML files:

| Setting | Cell lines | 
| --- | --- | 
| Regulatory class | Enhancers | 
| CFG strength | 1.0 | 
| Diffusion steps | 32 | 
| MCTS iterations | 32 | 
| Retained children | 8 | 
| Lookahead candidate pool | 800 | 
| Archive capacity | 64 |
| Exploration constant | 0.25 | 
| Independent searches per replicate | 128 |

DNA-CRAFT writes candidates from each search to `designed_sequences.csv`; the post-processing rule selects the highest-specificity sequence per `run_id` into `designed_sequences_processed.csv`.

### Evaluation and outputs

Cell-line natural references are the top 0.1% of MPRA sequences by measured target specificity (`reference_percentile=99.9`). Immune-cell references are atlas peaks accessible in the target and absent in the other seven selected immune cell types (relaxed to a summed off-target accessibility $\le 1$ when fewer than 100 peaks match), capped at 2,048 sequences with seed 42.

Evaluation computes Enformer specificity, Borzoi and AlphaGenome cross-oracle scores, motif and 3-mer correlations, sequence diversity, Shannon entropy, GC content, motif co-occurrence/spacing/orientation, and Fréchet distances in oracle and Nucleotide Transformer embedding spaces.

With default output paths, each workflow produces:

```text
results/benchmarks/<task>/
├── <method>/run_<replicate>/<target>/...
│   ├── sequences/designed_sequences.csv
│   └── evaluation/
│       ├── benchmark_full_metrics.csv
│       └── benchmark_summary_metrics.csv
└── consolidated/
    ├── final_results.csv
    └── final_results.tex
```

`<task>` is `human_cell_line` or `immune_cell`.

---

## Extend the benchmarks

### Use your own oracle

The shared `MCTS` class accepts any PyTorch oracle via `reward_model` that takes one-hot DNA of shape `(batch, 4, length)` in A/C/G/T order and returns `(batch, tasks)` or `(batch, tasks, 1)`. Move the oracle to the diffusion model's device, set it to `eval()`, and pass target indices via `on_task_indices` and `off_task_indices`.

For a new benchmark, add the oracle loader, target mappings, and evaluation reference data to the workflow (see the Gosai and CATlas drivers for reference).

### Add a design method

Add a driver under the workflow's `scripts/` directory and a corresponding Snakemake rule that writes a CSV with a `sequence` column containing the requested number of A/C/G/T sequences. Register the method in the Snakefile's supported-method list and wildcard constraints, add its parameters and seeds to `config/config.yaml`, and include it in `design.methods` and the table display-name mapping.

---

## Repository layout

```text
dna-craft/
├── configs_encode/                  Shared diffusion configuration tree
├── config_utils.py                  Hydra composition and custom resolvers
├── main_encode.py                   Diffusion training entry point
├── diffusion_encode_update_CFG.py   Diffusion model and sampling methods
├── general_mcts_MinGap.py           Shared DNA-CRAFT search implementation
├── dataloader_encode_CFG.py         ENCODE loading and tokenization
├── models/                          Diffusion backbones
├── data/processed/                  ENCODE diffusion training table
├── oracles/                         Oracle training, checkpoints, and registry
├── workflows/
│   ├── cell_line_enhancer_benchmark/
│   └── immune_cell_type_benchmark/
├── benchmark_metrics.py             Cell-line evaluation
├── benchmark_metrics_catlas.py      Immune-cell evaluation
├── benchmark_common.py              Shared evaluation utilities
├── benchmark_integrity.py           Evaluation provenance checks
├── envs/
│   ├── dna-craft.yml                Model training and inference environment
│   └── snakemake.yml                Snakemake 8.30.0 workflow environment
└── setup_env.sh                     Shell environment setup
```

---

## Citation

If you use DNA-CRAFT, please cite:

```bibtex
@misc{awasthi2026dnacraft,
  title         = {Designing Cell-Type-Specific Regulatory DNA with Guided Discrete Diffusion},
  author        = {Awasthi, Animesh and Stoll, Martin and Bednarsky, Raphael and Schaefer, Moritz and Bock, Christoph},
  year          = {2026},
  eprint        = {2604.20488},
  archivePrefix = {arXiv},
  primaryClass  = {q-bio.GN},
  doi           = {10.48550/arXiv.2604.20488},
  url           = {https://arxiv.org/abs/2604.20488}
}
```

If you use the ENCODE, Gosai MPRA, or CATlas datasets, please also cite their original publications (listed on the [dataset card](https://huggingface.co/datasets/BockLab/dna-craft-data)).

## Acknowledgments

This repository builds on [MDLM](https://github.com/kuleshov-group/mdlm), [Caduceus](https://github.com/kuleshov-group/caduceus), [Discrete Guidance](https://github.com/hnisonoff/discrete_guidance), [DRAKES](https://github.com/ChenyuWang-Monica/DRAKES), [PepTune](https://github.com/programmablebio/peptune), and [gReLU](https://github.com/Genentech/gReLU), as well as the pretrained models and public genomic datasets used in the benchmarks.

## License

Code in this repository is licensed under [GPL-3.0](https://github.com/epigen/dna-craft?tab=GPL-3.0-1-ov-file#GPL-3.0-1-ov-file). Pretrained DNA-CRAFT weights on Hugging Face are licensed under CC BY-NC 4.0. Upstream foundation models and source datasets remain subject to their respective licenses.

## Contact

For code questions or bug reports, please open a [GitHub issue](https://github.com/epigen/dna-craft/issues). For correspondence regarding the paper, contact Christoph Bock at `christoph.bock@meduniwien.ac.at`.
