"""Download the AlphaGenome-pytorch fold-0 pretrained weights from HuggingFace.
"""
import os

from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = HERE
REPO_ID = "gtca/alphagenome_pytorch"
FILENAME = "model_fold_0.safetensors"


def main() -> str:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME, local_dir=WEIGHTS_DIR)
    print(f"Downloaded {FILENAME} -> {path}")
    return path


if __name__ == "__main__":
    main()
