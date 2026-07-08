"""Shared helpers for the Streamlit ABSA app: preprocessing, model loading, prediction.

Loads the fine-tuned SBERT + sparse-attention model saved by absa_notebook_twitter.ipynb
(models/absa_model_sbert_twitter.pt) and predicts sentiment toward a given aspect.
"""
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import streamlit as st

# resolve paths from this file's location (app/ -> project root), independent of the run cwd
_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = str(_ROOT / "models" / "absa_model_sbert_twitter.pt")
REPORTS_DIR = str(_ROOT / "reports" / "twitter_sbert")
MAX_LEN = 64

# preset airline aspects the Input page starts from (the user can edit/add)
DEFAULT_ASPECTS = [
    "flight delay",
    "customer service",
    "baggage",
    "booking",
    "staff",
    "refund",
    "cancellation",
    "seat",
]

SENTIMENT_COLORS = {"negative": "#d62728", "neutral": "#7f7f7f", "positive": "#2ca02c"}


def model_exists():
    return os.path.exists(MODEL_PATH)


# --- preprocessing: identical to the training notebook (clean tweet + WordNet/POS lemmatize) ---
@st.cache_resource(show_spinner=False)
def _lemmatizer():
    import nltk
    for res in ["wordnet", "omw-1.4", "averaged_perceptron_tagger",
                "averaged_perceptron_tagger_eng", "punkt", "punkt_tab"]:
        try:
            nltk.download(res, quiet=True)
        except Exception:
            pass
    from nltk.stem import WordNetLemmatizer
    return WordNetLemmatizer()


def _wn_pos(tag):
    from nltk.corpus import wordnet
    return {"J": wordnet.ADJ, "V": wordnet.VERB, "N": wordnet.NOUN, "R": wordnet.ADV}.get(tag[0], wordnet.NOUN)


def preprocess(text):
    import nltk
    lemmatizer = _lemmatizer()
    s = re.sub(r"http\S+", " ", str(text))
    s = re.sub(r"@\w+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    tagged = nltk.pos_tag(nltk.word_tokenize(s))
    return " ".join(lemmatizer.lemmatize(w, _wn_pos(t)) for w, t in tagged)


# --- model (must match the class saved by absa_notebook_twitter.ipynb) ---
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
    def __init__(self, encoder_name, n_classes=3, proj=128, hidden=128, dropout=0.1):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(encoder_name)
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

    def forward(self, tok_ids, tok_mask, asp_ids, asp_mask):
        tokens = self.encoder(input_ids=tok_ids, attention_mask=tok_mask).last_hidden_state
        asp_hidden = self.encoder(input_ids=asp_ids, attention_mask=asp_mask).last_hidden_state
        aspect = torch.nn.functional.normalize(self._mean_pool(asp_hidden, asp_mask), p=2, dim=1)
        w = self.attention(tokens, tok_mask.float(), aspect)
        context = (w.unsqueeze(-1) * tokens).sum(1)
        rep = torch.cat([context, aspect], dim=-1)
        return self.head(self.norm(rep))


@st.cache_resource(show_spinner="Loading SBERT model…")
def load_model(model_path=MODEL_PATH):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(model_path, map_location=device)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ckpt["sbert_model"])
    model = SparseAttentionABSA(ckpt["sbert_model"], **ckpt["arch"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, tokenizer, ckpt["polarities"], device


@torch.no_grad()
def _predict_clean(clean_text, aspect):
    model, tokenizer, polarities, device = load_model()
    tt = tokenizer([clean_text], truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
    ta = tokenizer([aspect], truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
    probs = torch.softmax(
        model(tt["input_ids"], tt["attention_mask"], ta["input_ids"], ta["attention_mask"]), dim=1)[0]
    i = int(probs.argmax())
    return {
        "aspect": aspect,
        "sentiment": polarities[i],
        "confidence": float(probs[i]),
        "probs": {p: float(probs[k]) for k, p in enumerate(polarities)},
    }


def predict_aspects(text, aspects):
    """Predict sentiment for each aspect of one input (text preprocessed once)."""
    clean = preprocess(text)
    return [_predict_clean(clean, a.strip()) for a in aspects if a.strip()]
