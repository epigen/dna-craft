"""gReLU model settings for the Enformer and Borzoi oracles.

Both start from pretrained trunks shipped with gReLU and get a new ConvHead with
n_tasks outputs. crop_len=0 keeps every trunk output position.

  * Gosai MPRA: n_tasks=3 (hepg2, k562, sknsh), regression (MSE).
  * CATlas:     n_tasks=204 (h5ad obs order), binary accessibility (BCE).

Borzoi's U-Net trunk needs an input length divisible by 128. The 200 bp sequences
are padded to BORZOI_SEQ_LEN with centred Ns (grelu DFSeqDataset(seq_len=256),
end="both"). Inference must pad the same way; see benchmark_metrics*.BORZOI_SEQ_LEN.
Enformer takes the 200 bp sequences as they are.
"""

GOSAI_TASKS = ['hepg2', 'k562', 'sknsh']
GOSAI_N_TASKS = len(GOSAI_TASKS)
CATLAS_N_TASKS = 204

BORZOI_SEQ_LEN = 256


def enformer_params(n_tasks: int) -> dict:
    """model_params for grelu LightningModel: pretrained Enformer + new head."""
    return {
        'model_type': 'EnformerPretrainedModel',
        'n_tasks': n_tasks,
        'crop_len': 0,
    }


def borzoi_params(n_tasks: int) -> dict:
    """model_params for grelu LightningModel: pretrained Borzoi + new head."""
    return {
        'model_type': 'BorzoiPretrainedModel',
        'n_tasks': n_tasks,
        'crop_len': 0,
    }
