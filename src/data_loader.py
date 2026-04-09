"""
Task 1: Data Loading & Pipeline
================================
Downloads/generates the fake news dataset, performs EDA,
cleans data, and creates train/validation/test splits.
"""

import os
import sys
import pandas as pd
import numpy as np
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from wordcloud import WordCloud
from collections import Counter

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
VISUALS_DIR = os.path.join(BASE_DIR, "visuals")

for d in [RAW_DIR, PROCESSED_DIR, VISUALS_DIR]:
    os.makedirs(d, exist_ok=True)


# ── 1. Generate synthetic dataset ─────────────────────────────────────
def generate_dataset(n_samples=20000, seed=42):
    """
    Generate a realistic synthetic fake-news dataset.
    In a real project you would load from Kaggle / ISOT / FakeNewsNet.
    This generator creates articles with statistically distinct patterns
    for real vs fake so the ML model has meaningful signal to learn.
    """
    rng = np.random.default_rng(seed)

    # ── Realistic vocabulary pools ──
    real_openers = [
        "According to officials,", "In a statement released today,",
        "The government announced that", "Experts confirmed that",
        "A recent study published in", "Data from the census bureau shows",
        "The committee concluded that", "Following an investigation,",
        "In a press conference today,", "The report indicates that",
        "Sources familiar with the matter said", "Analysis of the data reveals",
        "The research team found that", "According to the latest figures,",
        "Officials briefed reporters that", "The peer-reviewed study shows",
        "Independent auditors verified that", "The department released data showing",
        "Based on multiple interviews,", "Court documents reveal that",
    ]

    fake_openers = [
        "BREAKING: You won't believe what", "SHOCKING revelation proves that",
        "Scientists are HIDING the truth about", "What THEY don't want you to know:",
        "EXPOSED! The secret plot to", "This changes EVERYTHING we know about",
        "URGENT: Leaked documents show", "The mainstream media WON'T report this:",
        "BOMBSHELL! Insider reveals that", "Share before they DELETE this:",
        "ALERT: Government cover-up of", "BANNED information about",
        "WAKE UP! The truth about", "They're LYING to you about",
        "SECRET documents prove that", "CONSPIRACY confirmed:",
        "HIDDEN truth finally revealed about", "CENSORED report shows",
        "What the ELITE don't want you to see:", "UNBELIEVABLE discovery about",
    ]

    real_topics = [
        "the economic outlook for the coming quarter remains cautiously optimistic as inflation shows signs of easing",
        "the new infrastructure bill allocates funding for bridge repairs and highway improvements across twelve states",
        "researchers at the university hospital published findings on a novel treatment approach for chronic conditions",
        "the international trade summit concluded with agreements on tariff reductions between member nations",
        "local authorities reported a decrease in crime rates following the implementation of community policing programs",
        "the central bank maintained interest rates steady citing stable employment figures and moderate growth",
        "the technology sector showed resilience in quarterly earnings despite broader market concerns about regulation",
        "election officials confirmed that early voting procedures will follow established protocols with additional security measures",
        "the environmental agency released updated guidelines for industrial emissions based on recent scientific assessments",
        "public health departments coordinated with hospitals to expand vaccination outreach in underserved communities",
        "the transportation department outlined plans for modernizing rail networks to improve commuter services",
        "agricultural experts provided recommendations for sustainable farming practices to address soil degradation",
        "the diplomatic negotiations resulted in a framework agreement addressing regional security concerns",
        "the judiciary issued a ruling clarifying regulatory authority over digital communications platforms",
        "the labor department reported employment statistics showing steady job growth across the manufacturing sector",
    ]

    fake_topics = [
        "aliens have been secretly controlling world governments and this leaked document proves everything",
        "the cure for all diseases has been suppressed by pharmaceutical companies for decades of profits",
        "microchips are being implanted through vaccines to track every citizen on the planet",
        "the earth is actually flat and NASA has been faking space missions since the beginning",
        "celebrities are secretly lizard people who shapeshift when they think nobody is watching them",
        "the government is using weather machines to create natural disasters and control populations",
        "a secret society of billionaires meets annually to decide the fate of humanity",
        "underground cities exist where the elite plan to survive the apocalypse they are engineering",
        "time travelers from the future have been warning us but the media covers it up completely",
        "ancient pyramids were built by extraterrestrials using technology we still cannot comprehend today",
        "the internet is being used to harvest human consciousness and transfer it to artificial beings",
        "a parallel universe has been discovered and the government is sending agents through portals",
        "mind control technology is being deployed through television signals and social media algorithms",
        "shadow government operatives have replaced key political leaders with obedient clones",
        "the ocean floor contains evidence of advanced civilizations that the establishment refuses to acknowledge",
    ]

    real_details = [
        "The data was collected over a period of six months and verified by independent analysts.",
        "Multiple sources confirmed the information through separate channels.",
        "The findings are consistent with previous research in this area.",
        "Officials emphasized that the results underwent rigorous peer review.",
        "The methodology followed established scientific protocols.",
        "Stakeholders were consulted during the development of these recommendations.",
        "The report includes a comprehensive analysis of available evidence.",
        "Experts from multiple institutions contributed to the assessment.",
        "The conclusions are supported by statistical analysis of the collected data.",
        "Further details will be released following additional review procedures.",
    ]

    fake_details = [
        "They DON'T want you to know this!! Share with everyone you know NOW!!!",
        "The mainstream media is SILENT about this because they are COMPLICIT!!!",
        "This is 100% PROOF that we've been lied to our ENTIRE LIVES!!!",
        "WAKE UP PEOPLE!!! The evidence is RIGHT IN FRONT OF YOUR EYES!!!",
        "If you don't share this RIGHT NOW it will be DELETED FOREVER!!!",
        "Anonymous insiders risked their LIVES to bring you this TRUTH!!!",
        "THIS IS NOT A DRILL!!! The coverup goes ALL THE WAY TO THE TOP!!!",
        "Every single thing you've been told is a LIE and here's PROOF!!!",
        "The EVIDENCE is OVERWHELMING but they keep CENSORING the truth!!!",
        "Only SHEEP believe the official story!! Open your EYES!!!",
    ]

    real_closings = [
        "Further updates are expected as more data becomes available.",
        "The full report is available on the organization's official website.",
        "Analysts will continue to monitor the situation closely.",
        "The committee is scheduled to reconvene next month to review progress.",
        "Additional details have been submitted for public comment.",
    ]

    fake_closings = [
        "SHARE THIS before it gets taken down!!! The clock is ticking!!!",
        "Like and subscribe for MORE TRUTH they don't want you to see!!!",
        "This is your LAST CHANCE to wake up before it's too late!!!",
        "Copy and paste this everywhere before the CENSORS find it!!!",
        "Tag everyone you know!! This NEEDS to go viral RIGHT NOW!!!",
    ]

    categories = ["politics", "health", "technology", "science", "economy",
                   "world", "education", "environment"]

    records = []
    half = n_samples // 2

    # ── Real articles ──
    for i in range(half):
        opener = rng.choice(real_openers)
        topic = rng.choice(real_topics)
        n_detail = rng.integers(2, 5)
        details = " ".join(rng.choice(real_details, size=n_detail, replace=False))
        closing = rng.choice(real_closings)
        title_words = topic.split()[:rng.integers(6, 12)]
        title = " ".join(title_words).capitalize()
        text = f"{opener} {topic}. {details} {closing}"
        records.append({
            "title": title,
            "text": text,
            "label": 1,  # 1 = Real
            "category": rng.choice(categories),
        })

    # ── Fake articles ──
    for i in range(half):
        opener = rng.choice(fake_openers)
        topic = rng.choice(fake_topics)
        n_detail = rng.integers(2, 5)
        details = " ".join(rng.choice(fake_details, size=n_detail, replace=False))
        closing = rng.choice(fake_closings)
        title_words = topic.split()[:rng.integers(5, 10)]
        title = " ".join(title_words).upper()  # fake titles tend to be ALL CAPS
        text = f"{opener} {topic}. {details} {closing}"
        records.append({
            "title": title,
            "text": text,
            "label": 0,  # 0 = Fake
            "category": rng.choice(categories),
        })

    df = pd.DataFrame(records)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    path = os.path.join(RAW_DIR, "fake_news_dataset.csv")
    df.to_csv(path, index=False)
    print(f"[Task 1] Dataset saved → {path}  ({len(df)} rows)")
    return df


# ── 2. Exploratory Data Analysis ──────────────────────────────────────
def run_eda(df):
    """Generate EDA charts and save to visuals/."""
    print("\n[Task 1] Running Exploratory Data Analysis …")

    label_map = {1: "Real", 0: "Fake"}
    df["label_name"] = df["label"].map(label_map)

    # 2a. Class distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#e74c3c", "#2ecc71"]

    counts = df["label_name"].value_counts()
    axes[0].bar(counts.index, counts.values, color=colors, edgecolor="black", linewidth=0.5)
    axes[0].set_title("Class Distribution", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Count")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 100, str(v), ha="center", fontweight="bold")

    # 2b. Article length distribution
    df["text_length"] = df["text"].str.len()
    for label, color in zip(["Real", "Fake"], ["#2ecc71", "#e74c3c"]):
        subset = df[df["label_name"] == label]["text_length"]
        axes[1].hist(subset, bins=50, alpha=0.6, label=label, color=color, edgecolor="black", linewidth=0.3)
    axes[1].set_title("Article Length Distribution", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Character count")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(os.path.join(VISUALS_DIR, "01_eda_distribution.png"), dpi=150)
    plt.close(fig)

    # 2c. Word clouds
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, label, title_str in zip(axes, [1, 0], ["Real News", "Fake News"]):
        text_blob = " ".join(df[df["label"] == label]["text"].values)
        wc = WordCloud(width=800, height=400, background_color="white",
                       max_words=100, colormap="viridis" if label == 1 else "magma").generate(text_blob)
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(title_str, fontsize=14, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(os.path.join(VISUALS_DIR, "02_wordclouds.png"), dpi=150)
    plt.close(fig)

    # 2d. Category distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    cat_counts = df.groupby(["category", "label_name"]).size().unstack(fill_value=0)
    cat_counts.plot(kind="bar", ax=ax, color=colors, edgecolor="black", linewidth=0.3)
    ax.set_title("Articles per Category", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_xlabel("")
    ax.legend(title="Label")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(os.path.join(VISUALS_DIR, "03_category_distribution.png"), dpi=150)
    plt.close(fig)

    # Summary stats
    print(f"  • Total articles : {len(df)}")
    print(f"  • Real articles  : {(df['label']==1).sum()}")
    print(f"  • Fake articles  : {(df['label']==0).sum()}")
    print(f"  • Categories     : {df['category'].nunique()}")
    print(f"  • Avg text length: Real={df[df['label']==1]['text_length'].mean():.0f}, "
          f"Fake={df[df['label']==0]['text_length'].mean():.0f}")
    print(f"  • Visuals saved  → {VISUALS_DIR}")


# ── 3. Clean data ─────────────────────────────────────────────────────
def clean_data(df):
    """Basic data cleaning and validation."""
    print("\n[Task 1] Cleaning data …")
    before = len(df)

    # Remove duplicates
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Remove empty/null
    df = df.dropna(subset=["text", "title"]).reset_index(drop=True)
    df = df[df["text"].str.strip().str.len() > 0].reset_index(drop=True)

    print(f"  • Rows before: {before}, after: {len(df)} (removed {before - len(df)} rows)")
    return df


# ── 4. Train / val / test split ───────────────────────────────────────
def split_data(df):
    """70 / 15 / 15 stratified split as per PRD."""
    print("\n[Task 1] Splitting data (70/15/15) …")
    X = df.drop(columns=["label"])
    y = df["label"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    # Save splits
    for name, Xi, yi in [("train", X_train, y_train),
                          ("val", X_val, y_val),
                          ("test", X_test, y_test)]:
        split_df = Xi.copy()
        split_df["label"] = yi
        path = os.path.join(PROCESSED_DIR, f"{name}.csv")
        split_df.to_csv(path, index=False)

    print(f"  • Train : {len(X_train)}")
    print(f"  • Val   : {len(X_val)}")
    print(f"  • Test  : {len(X_test)}")
    print(f"  • Saved → {PROCESSED_DIR}")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ── Run Task 1 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  TASK 1: Project Setup & Data Pipeline")
    print("=" * 60)
    df = generate_dataset(n_samples=20000)
    run_eda(df)
    df = clean_data(df)
    split_data(df)
    print("\n✅ Task 1 Complete!\n")
