"""Train the fine-tuned SBERT + sparse-attention ABSA model on the Twitter US Airline data.

Pipeline (same as absa_notebook_twitter.ipynb): load + preprocess → SBERT sentence embeddings →
Bayesian-search clustering + IDF to create aspect labels → fine-tune the sparse-attention
classifier → evaluate → export reports + save the model.

Run:  python src/train.py
"""
import os

import matplotlib
matplotlib.use("Agg")               # headless: save figures, don't open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, silhouette_score)
from sklearn.model_selection import train_test_split
from transformers import AutoModel, AutoTokenizer

import utils
from utils import (BATCH, DEVICE, EPOCHS, IDF_HI, IDF_LO, LR_ENCODER, LR_HEAD, MAX_LEN,
                   POLARITIES, SBERT_MODEL, SBERT_MODEL_PATH, SBERT_REPORTS_DIR,
                   SparseAttentionABSA, set_seed)
from preprocessing import load_data

TOKENIZER = None   # set in main()


class SBERTEncoder:
    """Frozen all-MiniLM-L6-v2 (mean pooling + normalize) — used only for clustering."""

    def __init__(self, model_name=SBERT_MODEL):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self.dim = self.model.config.hidden_size

    @torch.no_grad()
    def sentence(self, texts, batch_size=64):
        texts = list(texts)
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True, return_tensors="pt")
            hidden = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            mean = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            mean = torch.nn.functional.normalize(mean, p=2, dim=1)
            out.append(mean.cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.zeros((0, self.dim), dtype=np.float32)


# --- aspect discovery: Bayesian-search clustering + IDF labels ---
def bayesian_cluster(embeddings, k_min=6, k_max=12, n_calls=15, seed=42):
    k_max = min(k_max, len(embeddings) - 1)

    def fit_score(k):
        km = KMeans(n_clusters=int(k), n_init=10, random_state=seed).fit(embeddings)
        return km, silhouette_score(embeddings, km.labels_,
                                    sample_size=min(2000, len(embeddings)), random_state=seed)

    try:
        from skopt import gp_minimize
        from skopt.space import Integer
        history = {}

        def objective(params):
            k = int(params[0])
            if k not in history:
                history[k] = fit_score(k)
            return -history[k][1]

        res = gp_minimize(objective, [Integer(k_min, k_max)], n_calls=n_calls,
                          random_state=seed, n_initial_points=min(5, n_calls))
        best_k = int(res.x[0])
        km, sil = history[best_k]
    except Exception as exc:
        print("Bayesian search unavailable (", exc, "); scanning k instead.")
        scored = {k: fit_score(k) for k in range(k_min, k_max + 1)}
        best_k = max(scored, key=lambda k: scored[k][1])
        km, sil = scored[best_k]
    return km, km.labels_, best_k, float(sil)


def idf_aspect_labels(texts, cluster_labels, top_n=4, idf_lo=IDF_LO, idf_hi=IDF_HI):
    vec = TfidfVectorizer(stop_words="english", max_features=1000)
    tfidf = vec.fit_transform(texts)
    terms = np.array(vec.get_feature_names_out())
    band = (vec.idf_ >= idf_lo) & (vec.idf_ <= idf_hi)   # paper's informative IDF band (4-6)
    labels = np.asarray(cluster_labels)
    names = {}
    for c in sorted(set(labels)):
        mean_tfidf = np.asarray(tfidf[labels == c].mean(axis=0)).ravel()
        order = mean_tfidf.argsort()[::-1]
        banded = [i for i in order if band[i]][:top_n]
        if not banded:
            banded = list(order[:top_n])
        names[int(c)] = ", ".join(terms[banded])
    return names


# --- dataset + training ---
class ABSADataset(Dataset):
    def __init__(self, frame):
        self.texts = frame["text"].tolist()
        self.aspects = frame["aspect"].tolist()
        self.labels = [POLARITIES.index(p) for p in frame["polarity"]]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.texts[i], self.aspects[i], self.labels[i]


def collate(batch):
    texts, aspects, ys = zip(*batch)
    tt = TOKENIZER(list(texts), padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    ta = TOKENIZER(list(aspects), padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    y = torch.tensor(ys, dtype=torch.long)
    return tt["input_ids"], tt["attention_mask"], ta["input_ids"], ta["attention_mask"], y


@torch.no_grad()
def evaluate_f1(model, loader, device=DEVICE):
    model.eval()
    ys, ps = [], []
    for ti, tm, ai, am, y in loader:
        out = model(ti.to(device), tm.to(device), ai.to(device), am.to(device))
        ps.append(out.argmax(1).cpu())
        ys.append(y)
    return f1_score(torch.cat(ys).numpy(), torch.cat(ps).numpy(), average="macro")


def train_model(model, train_ds, val_ds, epochs=EPOCHS, device=DEVICE):
    tr = DataLoader(train_ds, batch_size=BATCH, shuffle=True, collate_fn=collate)
    va = DataLoader(val_ds, batch_size=BATCH, shuffle=False, collate_fn=collate)
    enc_ids = {id(p) for p in model.encoder.parameters()}
    enc_params = [p for p in model.parameters() if id(p) in enc_ids]
    head_params = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": LR_ENCODER},
        {"params": head_params, "lr": LR_HEAD},
    ])
    crit = nn.CrossEntropyLoss()
    model.to(device)
    history, best_f1, best_state = [], -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for ti, tm, ai, am, y in tr:
            ti, tm, ai, am, y = ti.to(device), tm.to(device), ai.to(device), am.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(ti, tm, ai, am), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        vf1 = evaluate_f1(model, va, device)
        history.append(total / len(train_ds))
        print(f"epoch {ep}: train_loss={history[-1]:.4f}  val_macroF1={vf1:.4f}")
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    print("restored best val macro-F1 =", round(best_f1, 4))
    return history


@torch.no_grad()
def predict(model, dataset, device=DEVICE):
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=False, collate_fn=collate)
    model.eval()
    preds = []
    for ti, tm, ai, am, _ in loader:
        preds.append(model(ti.to(device), tm.to(device), ai.to(device), am.to(device)).argmax(1).cpu())
    return torch.cat(preds).numpy()


def export_reports(y_te, pred, test_df, report_dir=SBERT_REPORTS_DIR):
    os.makedirs(report_dir, exist_ok=True)
    report_txt = classification_report(y_te, pred, target_names=POLARITIES, zero_division=0)
    with open(os.path.join(report_dir, "classification_report.txt"), "w") as f:
        f.write("SBERT + Sparse Attention (fine-tuned) - Twitter US Airline test set\n\n")
        f.write(report_txt)

    cm = confusion_matrix(y_te, pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(POLARITIES)
    ax.set_yticks(range(3)); ax.set_yticklabels(POLARITIES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Confusion matrix - SBERT sparse attention")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.tight_layout()
    fig.savefig(os.path.join(report_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    pd.DataFrame([{"model": "SBERT+SparseAttention",
                   "accuracy": round(accuracy_score(y_te, pred), 3),
                   "macro_F1": round(f1_score(y_te, pred, average="macro", zero_division=0), 3)}]
                 ).to_csv(os.path.join(report_dir, "metrics.csv"), index=False)

    err = test_df.copy()
    err["pred"] = [POLARITIES[p] for p in pred]
    err = err[err["polarity"] != err["pred"]]
    err[["text", "aspect", "polarity", "pred"]].to_csv(os.path.join(report_dir, "error_analysis.csv"), index=False)
    print("wrote reports ->", report_dir)


def save_model(model, path=SBERT_MODEL_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ckpt = {
        "state_dict": model.state_dict(),
        "sbert_model": SBERT_MODEL,
        "polarities": POLARITIES,
        "arch": {"n_classes": 3, "proj": 128, "hidden": 128},
    }
    torch.save(ckpt, path)
    print("saved model ->", path, f"({os.path.getsize(path) / (1024 * 1024):.1f} MB)")


def main():
    global TOKENIZER
    set_seed()

    print("loading + preprocessing data…")
    df = load_data()
    print(len(df), "tweets |", df["polarity"].value_counts().to_dict())

    print("embedding + clustering for aspect discovery…")
    enc = SBERTEncoder()
    sent_emb = enc.sentence(df["text"].tolist())
    km, clabels, best_k, sil = bayesian_cluster(sent_emb)
    topics = idf_aspect_labels(df["text"].tolist(), clabels)
    print("best k =", best_k, " silhouette =", round(sil, 3))
    for c, name in topics.items():
        print("  cluster", c, ":", name)
    df["cluster"] = clabels
    df["aspect"] = [topics[int(c)] for c in clabels]

    train_df, test_df = train_test_split(df, test_size=0.25, random_state=42, stratify=df["polarity"])
    train_df, val_df = train_test_split(train_df, test_size=0.15, random_state=42, stratify=train_df["polarity"])
    print("train / val / test =", len(train_df), len(val_df), len(test_df))

    TOKENIZER = AutoTokenizer.from_pretrained(SBERT_MODEL)
    model = SparseAttentionABSA(SBERT_MODEL)
    train_model(model, ABSADataset(train_df), ABSADataset(val_df))

    pred = predict(model, ABSADataset(test_df))
    y_te = np.array([POLARITIES.index(p) for p in test_df["polarity"]])
    print(classification_report(y_te, pred, target_names=POLARITIES, zero_division=0))

    export_reports(y_te, pred, test_df)
    save_model(model)


if __name__ == "__main__":
    main()
