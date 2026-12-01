# Oracles

Everything about the sequence-to-activity oracles in one place: the training scripts,
the architectures, the training data with its splits, the trained checkpoints and the
evaluation helpers.

## Layout

```
oracles/
├── registry.py              pinned checkpoint per (architecture, dataset, split)
├── training_scripts/        one script per architecture x dataset, plus slurm/ launchers
├── architectures/           gReLU model settings, AlphaGenome head, pretrained weights
├── datasets/                gosai/ and catlas/: split CSVs + make_splits.py; loaders.py
├── checkpoints/             <architecture>/<dataset>/<split>/<file>
└── evaluation/              Gosai oracle evaluator, CATlas AUROC/AUPRC helpers
```

## Splits

| split  | trains on       | validates on         |
|--------|-----------------|----------------------|
| design | design half     | eval half            |
| eval   | eval half       | design half          |
| full   | `*_all.csv` 90% | `*_all.csv` 10% (random, seed 42) |

The halves come from MMseqs2 clusters at 80% identity. Whole clusters go to one half
(about 50/50), so no two sequences that are more than 80% identical sit in different
halves. Scripts: `datasets/gosai/make_splits.py`, `datasets/catlas/make_splits.py`.

The design methods use the **design** oracle. The benchmark scores the designs with
the **eval** oracle. Borzoi and AlphaGenome give a second and a third eval-split score
from a different architecture.

## Oracles

| architecture | dataset | split  | checkpoint (in `checkpoints/`)                   | used by the benchmark for |
|--------------|---------|--------|--------------------------------------------------|---------------------------|
| Enformer     | gosai   | design | `enformer/gosai/design/epoch=7-step=2872.ckpt`   | guiding design            |
| Enformer     | gosai   | eval   | `enformer/gosai/eval/epoch=8-step=3231.ckpt`     | scoring designs           |
| Enformer     | gosai   | full   | `enformer/gosai/full/epoch=14-step=9705.ckpt`    | `minGap_gosai`            |
| Enformer     | catlas  | design | `enformer/catlas/design/epoch=6-step=3836.ckpt`  | guiding design            |
| Enformer     | catlas  | eval   | `enformer/catlas/eval/epoch=7-step=4384.ckpt`    | scoring designs           |
| Enformer     | catlas  | full   | `enformer/catlas/full/epoch=0-step=986.ckpt`     | not used                  |
| Borzoi       | gosai   | eval   | `borzoi/gosai/eval/epoch=3-step=720.ckpt`        | cross-oracle score        |
| Borzoi       | catlas  | eval   | `borzoi/catlas/eval/epoch=1-step=548.ckpt`       | cross-oracle score        |
| AlphaGenome  | gosai   | eval   | `alphagenome/gosai/eval/best.pt`                 | cross-oracle score        |
| AlphaGenome  | catlas  | eval   | `alphagenome/catlas/eval/best.pt`                | cross-oracle score        |

`registry.py` holds this table in code. `benchmark_metrics.py` and
`benchmark_metrics_catlas.py` read their defaults from it. The workflow configs repeat
the same absolute paths. Each Enformer and Borzoi folder also keeps its `last.ckpt`.

The released Gosai Borzoi evaluation model uses `epoch=3-step=720.ckpt`.
Historical published Gosai Borzoi scores used `last.ckpt`. Evaluations with the
released checkpoint can therefore produce different scores.

## Training settings

|                 | Enformer                  | Borzoi                         | AlphaGenome                                        |
|-----------------|---------------------------|--------------------------------|----------------------------------------------------|
| model           | gReLU `EnformerPretrainedModel` + new head | gReLU `BorzoiPretrainedModel` + new head | AlphaGenome trunk (fold-0 weights, heads removed) + `MPRAHead3` |
| input           | 200 bp                    | 200 bp padded to 256 bp with Ns | 200 bp                                            |
| Gosai task      | 3 outputs, MSE            | 3 outputs, MSE                 | 3 outputs, MSE                                     |
| CATlas task     | 204 outputs, BCE          | 204 outputs, BCE               | 204 outputs, BCE                                   |
| optimizer       | Adam, lr 1e-4             | Adam, lr 1e-4                  | AdamW, head lr 1e-3, encoder lr 1e-4, bf16         |
| conda env       | `mdlmv3`                  | `mdlmv3`                       | `alphagenome_v312` (or `mdlmv3`)                   |

AlphaGenome has two strategies: `probe` (frozen encoder) and `full` (encoder fine-tuned).
Both checkpoints in use are `full`.

## Retraining

Run from the repo root, for example:

```bash
python oracles/training_scripts/train_enformer_gosai.py
python oracles/training_scripts/train_borzoi_catlas.py --split eval
python oracles/training_scripts/train_alphagenome_gosai.py --strategy full --name eval
```

or submit a launcher from `training_scripts/slurm/` (`mkdir -p logs` there first).

A new run writes to `checkpoints/<architecture>/<dataset>/<split>/new_runs/`. The
benchmark keeps using the pinned file. To switch, move the new file next to the old one,
then change `registry.py` and the paths in both workflow `config/config.yaml` files.
The immune evaluation jobs then rerun, because their integrity signature includes the
checkpoint contents.

## Not here

- Immune-only CSVs (`catlas_immune*.csv`, DAR tables) and their scripts stay in
  `data/splitting_catlas/`. They read the split CSVs from `oracles/datasets/catlas/`.
- The evaluation scripts and result tables from the NeurIPS revision stay in
  `revisions/NeurIPS_2026/final_experiments/R3_W7_*`. They import the shared helpers
  from here, but their checkpoint paths still point to the old guided-dna-diffusion layout.
