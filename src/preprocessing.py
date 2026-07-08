"""Tweet preprocessing and dataset loading (clean + WordNet/POS lemmatize)."""
import re

import pandas as pd

from utils import TWEETS_CSV, POLARITIES

_NLTK_RESOURCES = ["wordnet", "omw-1.4", "averaged_perceptron_tagger",
                   "averaged_perceptron_tagger_eng", "punkt", "punkt_tab"]
_lemmatizer = None


def ensure_nltk():
    """Download the corpora needed for lemmatization + POS tagging (idempotent)."""
    import nltk
    for res in _NLTK_RESOURCES:
        try:
            nltk.download(res, quiet=True)
        except Exception:
            pass


def _get_lemmatizer():
    global _lemmatizer
    if _lemmatizer is None:
        ensure_nltk()
        from nltk.stem import WordNetLemmatizer
        _lemmatizer = WordNetLemmatizer()
    return _lemmatizer


def _wn_pos(tag):
    from nltk.corpus import wordnet
    return {"J": wordnet.ADJ, "V": wordnet.VERB, "N": wordnet.NOUN, "R": wordnet.ADV}.get(tag[0], wordnet.NOUN)


def clean_tweet(s):
    s = re.sub(r"http\S+", " ", str(s))     # URLs
    s = re.sub(r"@\w+", " ", s)             # @mentions (incl. the airline handle)
    s = re.sub(r"\s+", " ", s).strip()      # collapse whitespace
    return s


def lemmatize(text):
    import nltk
    lemmatizer = _get_lemmatizer()
    tagged = nltk.pos_tag(nltk.word_tokenize(text))
    return " ".join(lemmatizer.lemmatize(w, _wn_pos(t)) for w, t in tagged)


def preprocess(text):
    """Clean then lemmatize a single string (used by both training and inference)."""
    return lemmatize(clean_tweet(text))


def load_data(path=TWEETS_CSV):
    """Load the Twitter US Airline dataset as a df with columns text / polarity / negativereason.

    `text` is cleaned + lemmatized; `polarity` is the gold airline_sentiment.
    """
    raw = pd.read_csv(path)
    df = raw[["text", "airline_sentiment", "negativereason"]].rename(columns={"airline_sentiment": "polarity"})
    df = df[df["polarity"].isin(POLARITIES)].copy()
    df["text"] = df["text"].astype(str).map(clean_tweet).map(lemmatize)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df
