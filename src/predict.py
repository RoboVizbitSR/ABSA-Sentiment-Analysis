"""Load the saved SBERT model and predict aspect-level sentiment for new text.

Importable (the Streamlit app / notebooks can call `predict_aspect`) and runnable as a demo:
    python src/predict.py
"""
import torch

from utils import DEVICE, MAX_LEN, SBERT_MODEL_PATH, SparseAttentionABSA
from preprocessing import preprocess

_model = None
_tokenizer = None
_polarities = None


def load_model(path=SBERT_MODEL_PATH):
    """Load (once) the fine-tuned SBERT sparse-attention model + its tokenizer."""
    global _model, _tokenizer, _polarities
    if _model is not None:
        return _model, _tokenizer, _polarities
    from transformers import AutoTokenizer
    ckpt = torch.load(path, map_location=DEVICE)
    _tokenizer = AutoTokenizer.from_pretrained(ckpt["sbert_model"])
    _model = SparseAttentionABSA(ckpt["sbert_model"], **ckpt["arch"]).to(DEVICE)
    _model.load_state_dict(ckpt["state_dict"])
    _model.eval()
    _polarities = ckpt["polarities"]
    return _model, _tokenizer, _polarities


@torch.no_grad()
def predict_aspect(text, aspect):
    """Return (sentiment, confidence) for one (text, aspect) pair. Text is cleaned + lemmatized."""
    model, tokenizer, polarities = load_model()
    clean = preprocess(text)
    tt = tokenizer([clean], truncation=True, max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
    ta = tokenizer([aspect], truncation=True, max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
    probs = torch.softmax(
        model(tt["input_ids"], tt["attention_mask"], ta["input_ids"], ta["attention_mask"]), dim=1)[0]
    i = int(probs.argmax())
    return polarities[i], float(probs[i])


def predict_aspects(text, aspects):
    """Return a list of {aspect, sentiment, confidence} for many aspects of one text."""
    out = []
    for a in aspects:
        if not a.strip():
            continue
        sentiment, confidence = predict_aspect(text, a.strip())
        out.append({"aspect": a.strip(), "sentiment": sentiment, "confidence": confidence})
    return out


def main():
    examples = [
        ("Flight delayed over three hours and no updates at the gate.", "delay"),
        ("Thanks so much for rebooking me so quickly, great help!", "service"),
        ("You lost my bag and no one will answer the phone.", "baggage"),
    ]
    load_model()
    for text, aspect in examples:
        sentiment, confidence = predict_aspect(text, aspect)
        print(f"[{aspect:>8}]  {sentiment:<8} ({confidence:.0%})   <-  {text}")


if __name__ == "__main__":
    main()
