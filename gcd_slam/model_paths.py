"""Fixed locations for model weights shipped outside the source checkout."""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = REPO_ROOT / "checkpoint"

RAM_CHECKPOINT = CHECKPOINT_DIR / "ram_plus_swin_large_14m.pth"
SAM3_CHECKPOINT = CHECKPOINT_DIR / "sam3.pt"
SAM3_BPE_VOCAB = CHECKPOINT_DIR / "bpe_simple_vocab_16e6.txt.gz"
DA3_MODEL = CHECKPOINT_DIR / "DA3"
MEGALOC_CHECKPOINT = CHECKPOINT_DIR / "megaloc.torch"
