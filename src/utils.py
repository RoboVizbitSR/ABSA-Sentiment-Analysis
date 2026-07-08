"""Shared paths, config, and the sparse-attention model class.

Central place so preprocessing / train / predict all agree on where files live and how the
model is built. Paths are resolved from this file's location, so scripts work no matter what
directory you run them from.
"""
from pathlib import Path

import torch
import torch.nn as nn

# --- paths (resolved relative to the project root, not the current working directory) ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TWEETS_CSV = DATA_DIR / "Tweets.csv"
SBERT_MODEL_PATH = MODELS_DIR / "absa_model_sbert_twitter.pt"
SBERT_REPORTS_DIR = REPORTS_DIR / "twitter_sbert"

# --- config ---
SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
POLARITIES = ["negative", "neutral", "positive"]
IDF_LO, IDF_HI = 4.0, 6.0        # paper's informative IDF band for aspect labels
MAX_LEN = 64                      # tweets are short
BATCH = 32
LR_ENCODER = 2e-5                # fine-tune the transformer gently
LR_HEAD = 1e-3                   # train the sparse-attention head faster
EPOCHS = 4                       # fine-tuning converges fast; early-stopping guards overfit
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed=42):
    import numpy as np
    np.random.seed(seed)
    torch.manual_seed(seed)


# --- model (shared by train.py and predict.py) ---
def sparsemax(z, dim=-1):
    z = z - z.max(dim=dim, keepdim=True).values
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    rng = torch.arange(1, z.size(dim) + 1, device=z.device, dtype=z.dtype)
    shape = [1] * z.dim()
    shape[dim] = -1
    rng = rng.view(shape)
    z_cumsum = z_sorted.cumsum(dim)
    support = (1 + rng * z_sorted) > z_cumsum
    k = support.sum(dim=dim, keepdim=True).clamp(min=1)
    tau = (z_cumsum.gather(dim, k - 1) - 1) / k.to(z.dtype)
    return torch.clamp(z - tau, min=0)


class SparseAttentionABSA(nn.Module):
    """Aspect-conditioned sparsemax attention over a transformer fine-tuned end-to-end."""

    def __init__(self, encoder_name=SBERT_MODEL, n_classes=3, proj=128, hidden=128, dropout=0.1):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(encoder_name)   # trainable (fine-tuned)
        dim = self.encoder.config.hidden_size
        self.tok_proj = nn.Linear(dim, proj)
        self.asp_proj = nn.Linear(dim, proj)
        self.scale = proj ** 0.5
        self.norm = nn.LayerNorm(dim * 2)
        self.head = nn.Sequential(
            nn.Linear(dim * 2, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes))

    @staticmethod
    def _mean_pool(hidden, mask):
        m = mask.unsqueeze(-1).float()
        return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)

    def attention(self, tokens, mask, aspect):
        tp = self.tok_proj(tokens)
        ap = self.asp_proj(aspect).unsqueeze(1)
        scores = (tp * ap).sum(-1) / self.scale
        scores = scores + (mask - 1.0) * 1e9
        return sparsemax(scores, dim=1)

    def forward(self, tok_ids, tok_mask, asp_ids, asp_mask, return_attn=False):
        tokens = self.encoder(input_ids=tok_ids, attention_mask=tok_mask).last_hidden_state
        asp_hidden = self.encoder(input_ids=asp_ids, attention_mask=asp_mask).last_hidden_state
        aspect = torch.nn.functional.normalize(self._mean_pool(asp_hidden, asp_mask), p=2, dim=1)
        w = self.attention(tokens, tok_mask.float(), aspect)
        context = (w.unsqueeze(-1) * tokens).sum(1)
        rep = torch.cat([context, aspect], dim=-1)
        logits = self.head(self.norm(rep))
        return (logits, w) if return_attn else logits
