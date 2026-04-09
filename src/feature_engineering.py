"""
Task 2: Text Preprocessing & Feature Engineering
==================================================
Builds the NLP preprocessing pipeline and extracts
TF-IDF, linguistic, and writing-style features.
"""

import os, re, string
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
VISUALS_DIR = os.path.join(BASE_DIR, "visuals")
os.makedirs(MODELS_DIR, exist_ok=True)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()
SIA = SentimentIntensityAnalyzer()


# ── 1. Text cleaning ──────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Normalize, strip HTML, lowercase, remove stopwords, lemmatize."""
    text = re.sub(r"<.*?>", " ", text)                 # HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)      # URLs
    text = re.sub(r"[^a-zA-Z\s]", " ", text)           # non-alpha
    text = text.lower().strip()
    tokens = word_tokenize(text)
    tokens = [LEMMATIZER.lemmatize(w) for w in tokens if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)


# ── 2. Linguistic features ────────────────────────────────────────────
def extract_linguistic_features(text_raw: str) -> dict:
    """Extract sentiment, readability, POS patterns, writing style."""

    # Sentiment (VADER)
    sentiment = SIA.polarity_scores(text_raw)

    # Sentence-level stats
    sentences = sent_tokenize(text_raw)
    n_sentences = max(len(sentences), 1)
    words = word_tokenize(text_raw)
    n_words = max(len(words), 1)
    avg_sentence_len = n_words / n_sentences

    # Simple readability proxy (average word length)
    avg_word_len = np.mean([len(w) for w in words]) if words else 0

    # Capitalization features
    n_upper = sum(1 for c in text_raw if c.isupper())
    upper_ratio = n_upper / max(len(text_raw), 1)
    all_caps_words = sum(1 for w in words if w.isupper() and len(w) > 1)
    all_caps_ratio = all_caps_words / n_words

    # Punctuation features
    n_exclamation = text_raw.count("!")
    n_question = text_raw.count("?")
    n_dots = text_raw.count("...")
    punct_ratio = sum(1 for c in text_raw if c in string.punctuation) / max(len(text_raw), 1)

    # POS tag distribution
    try:
        tags = nltk.pos_tag(words[:200])  # limit for speed
        tag_counts = {}
        for _, tag in tags:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
        n_tags = max(len(tags), 1)
        noun_ratio = sum(v for k, v in tag_counts.items() if k.startswith("NN")) / n_tags
        verb_ratio = sum(v for k, v in tag_counts.items() if k.startswith("VB")) / n_tags
        adj_ratio = sum(v for k, v in tag_counts.items() if k.startswith("JJ")) / n_tags
    except Exception:
        noun_ratio = verb_ratio = adj_ratio = 0.0

    # Clickbait / emotional indicators
    clickbait_phrases = [
        "you won't believe", "shocking", "breaking", "exposed", "secret",
        "they don't want", "wake up", "banned", "censored", "urgent",
        "share before", "goes viral", "mind blowing", "unbelievable",
    ]
    text_lower = text_raw.lower()
    clickbait_count = sum(1 for p in clickbait_phrases if p in text_lower)

    return {
        "sentiment_pos": sentiment["pos"],
        "sentiment_neg": sentiment["neg"],
        "sentiment_neu": sentiment["neu"],
        "sentiment_compound": sentiment["compound"],
        "n_sentences": n_sentences,
        "n_words": n_words,
        "avg_sentence_len": avg_sentence_len,
        "avg_word_len": avg_word_len,
        "upper_ratio": upper_ratio,
        "all_caps_ratio": all_caps_ratio,
        "n_exclamation": n_exclamation,
        "n_question": n_question,
        "punct_ratio": punct_ratio,
        "noun_ratio": noun_ratio,
        "verb_ratio": verb_ratio,
        "adj_ratio": adj_ratio,
        "clickbait_count": clickbait_count,
    }


# ── 3. Full feature pipeline ──────────────────────────────────────────
def build_features(train_df, val_df, test_df):
    """
    Build TF-IDF + linguistic features for all splits.
    Saves the TF-IDF vectorizer and feature matrices.
    """
    print("\n[Task 2] Cleaning text …")
    train_df["clean_text"] = train_df["text"].apply(clean_text)
    val_df["clean_text"] = val_df["text"].apply(clean_text)
    test_df["clean_text"] = test_df["text"].apply(clean_text)

    # ── TF-IDF ──
    print("[Task 2] Fitting TF-IDF (max 10 000 features) …")
    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2),
                            min_df=3, max_df=0.95, sublinear_tf=True)
    X_train_tfidf = tfidf.fit_transform(train_df["clean_text"])
    X_val_tfidf   = tfidf.transform(val_df["clean_text"])
    X_test_tfidf  = tfidf.transform(test_df["clean_text"])

    # Save vectorizer
    joblib.dump(tfidf, os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
    print(f"  • TF-IDF shape: {X_train_tfidf.shape}")

    # ── Linguistic features ──
    print("[Task 2] Extracting linguistic features …")
    ling_train = pd.DataFrame(train_df["text"].apply(extract_linguistic_features).tolist())
    ling_val   = pd.DataFrame(val_df["text"].apply(extract_linguistic_features).tolist())
    ling_test  = pd.DataFrame(test_df["text"].apply(extract_linguistic_features).tolist())

    ling_cols = ling_train.columns.tolist()
    joblib.dump(ling_cols, os.path.join(MODELS_DIR, "ling_feature_names.pkl"))
    print(f"  • Linguistic features: {len(ling_cols)}")

    # ── Combine ──
    X_train = hstack([X_train_tfidf, csr_matrix(ling_train.values)])
    X_val   = hstack([X_val_tfidf,   csr_matrix(ling_val.values)])
    X_test  = hstack([X_test_tfidf,  csr_matrix(ling_test.values)])

    y_train = train_df["label"].values
    y_val   = val_df["label"].values
    y_test  = test_df["label"].values

    print(f"  • Final feature shape: {X_train.shape}")

    # ── Visualise top TF-IDF terms ──
    _plot_top_tfidf(tfidf, X_train_tfidf, y_train)

    # ── Visualise linguistic feature distributions ──
    _plot_linguistic(ling_train, y_train)

    return X_train, X_val, X_test, y_train, y_val, y_test


def _plot_top_tfidf(tfidf, X_tfidf, y):
    """Bar chart: top 15 TF-IDF terms for each class."""
    feature_names = np.array(tfidf.get_feature_names_out())
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, label, title, color in zip(axes, [1, 0],
                                        ["Real News – Top TF-IDF", "Fake News – Top TF-IDF"],
                                        ["#2ecc71", "#e74c3c"]):
        idx = np.where(y == label)[0]
        mean_tfidf = np.asarray(X_tfidf[idx].mean(axis=0)).flatten()
        top_idx = mean_tfidf.argsort()[-15:][::-1]
        ax.barh(feature_names[top_idx][::-1], mean_tfidf[top_idx][::-1],
                color=color, edgecolor="black", linewidth=0.3)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Mean TF-IDF")

    plt.tight_layout()
    fig.savefig(os.path.join(VISUALS_DIR, "04_top_tfidf.png"), dpi=150)
    plt.close(fig)
    print(f"  • TF-IDF chart saved → visuals/04_top_tfidf.png")


def _plot_linguistic(ling_df, y):
    """Box-plots of key linguistic features."""
    ling_df = ling_df.copy()
    ling_df["label"] = y
    ling_df["label"] = ling_df["label"].map({1: "Real", 0: "Fake"})

    feats = ["sentiment_compound", "upper_ratio", "all_caps_ratio",
             "n_exclamation", "clickbait_count", "avg_sentence_len"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    palette = {"Real": "#2ecc71", "Fake": "#e74c3c"}

    for ax, feat in zip(axes.ravel(), feats):
        sns.boxplot(data=ling_df, x="label", y=feat, ax=ax, palette=palette,
                    fliersize=1)
        ax.set_title(feat, fontsize=12, fontweight="bold")
        ax.set_xlabel("")

    plt.suptitle("Linguistic Feature Distributions", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(os.path.join(VISUALS_DIR, "05_linguistic_features.png"), dpi=150)
    plt.close(fig)
    print(f"  • Linguistic chart saved → visuals/05_linguistic_features.png")


# ── Run Task 2 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  TASK 2: Text Preprocessing & Feature Engineering")
    print("=" * 60)

    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    val_df   = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"))
    test_df  = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))

    X_train, X_val, X_test, y_train, y_val, y_test = build_features(train_df, val_df, test_df)

    # Cache for downstream tasks
    from scipy.sparse import save_npz
    save_npz(os.path.join(PROCESSED_DIR, "X_train.npz"), X_train)
    save_npz(os.path.join(PROCESSED_DIR, "X_val.npz"), X_val)
    save_npz(os.path.join(PROCESSED_DIR, "X_test.npz"), X_test)
    np.save(os.path.join(PROCESSED_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(PROCESSED_DIR, "y_val.npy"), y_val)
    np.save(os.path.join(PROCESSED_DIR, "y_test.npy"), y_test)

    print("\n✅ Task 2 Complete!\n")
