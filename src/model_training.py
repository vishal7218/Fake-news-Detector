"""
Task 3: Model Training & Evaluation
=====================================
Trains Logistic Regression, Naive Bayes, Random Forest, SVM, XGBoost.
Evaluates with Accuracy, Precision, Recall, F1, AUC-ROC.
Uses 5-fold stratified CV.
"""

import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from scipy.sparse import load_npz

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report,
                             confusion_matrix, RocCurveDisplay)
from sklearn.calibration import CalibratedClassifierCV

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
VISUALS_DIR = os.path.join(BASE_DIR, "visuals")
os.makedirs(MODELS_DIR, exist_ok=True)


# ── Load cached features ──────────────────────────────────────────────
def load_features():
    X_train = load_npz(os.path.join(PROCESSED_DIR, "X_train.npz"))
    X_val   = load_npz(os.path.join(PROCESSED_DIR, "X_val.npz"))
    X_test  = load_npz(os.path.join(PROCESSED_DIR, "X_test.npz"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    y_val   = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))
    y_test  = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── Define models ─────────────────────────────────────────────────────
def get_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs", random_state=42
        ),
        "SGD Classifier": SGDClassifier(
            loss="modified_huber", max_iter=1000, random_state=42, n_jobs=-1
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None, random_state=42, n_jobs=-1
        ),
        "Linear SVM": CalibratedClassifierCV(
            LinearSVC(max_iter=2000, C=1.0, random_state=42), cv=3
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=42, use_label_encoder=False,
            eval_metric="logloss", verbosity=0
        ),
    }


# ── Train and evaluate ────────────────────────────────────────────────
def train_and_evaluate(X_train, X_val, X_test, y_train, y_val, y_test):
    models = get_models()
    results = []
    trained_models = {}

    # 5-fold Stratified CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    for name, model in models.items():
        print(f"\n  Training: {name} …")
        t0 = time.time()

        # Cross-validation on training set
        cv_results = cross_validate(
            model, X_train, y_train, cv=cv, scoring=scoring,
            return_train_score=False, n_jobs=-1
        )

        # Fit on full training set
        model.fit(X_train, y_train)
        elapsed = time.time() - t0

        # Predict on validation set
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else None

        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred)
        rec = recall_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        auc = roc_auc_score(y_val, y_proba) if y_proba is not None else 0.0

        results.append({
            "Model": name,
            "CV_Accuracy": f"{cv_results['test_accuracy'].mean():.4f} ± {cv_results['test_accuracy'].std():.4f}",
            "Val_Accuracy": acc,
            "Val_Precision": prec,
            "Val_Recall": rec,
            "Val_F1": f1,
            "Val_AUC_ROC": auc,
            "Train_Time_s": round(elapsed, 2),
        })

        trained_models[name] = model

        print(f"    Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  "
              f"F1={f1:.4f}  AUC={auc:.4f}  ({elapsed:.1f}s)")

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(MODELS_DIR, "model_comparison.csv"), index=False)
    print(f"\n  Model comparison saved → models/model_comparison.csv")
    return results_df, trained_models


# ── Visualizations ────────────────────────────────────────────────────
def plot_model_comparison(results_df):
    """Bar chart comparing all models on key metrics."""
    metrics = ["Val_Accuracy", "Val_Precision", "Val_Recall", "Val_F1", "Val_AUC_ROC"]
    fig, ax = plt.subplots(figsize=(14, 6))

    x = np.arange(len(results_df))
    width = 0.15
    colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6", "#e74c3c"]

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        offset = (i - 2) * width
        bars = ax.bar(x + offset, results_df[metric], width, label=metric.replace("Val_", ""),
                      color=color, edgecolor="black", linewidth=0.3)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Model"], fontsize=10)
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison – Validation Metrics", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(VISUALS_DIR, "06_model_comparison.png"), dpi=150)
    plt.close(fig)
    print(f"  • Comparison chart saved → visuals/06_model_comparison.png")


def plot_confusion_matrices(trained_models, X_val, y_val):
    """Confusion matrices for all models."""
    n = len(trained_models)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, trained_models.items()):
        y_pred = model.predict(X_val)
        cm = confusion_matrix(y_val, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Fake", "Real"], yticklabels=["Fake", "Real"])
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")

    plt.suptitle("Confusion Matrices (Validation Set)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(VISUALS_DIR, "07_confusion_matrices.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  • Confusion matrices saved → visuals/07_confusion_matrices.png")


def plot_roc_curves(trained_models, X_val, y_val):
    """ROC curves for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6", "#e74c3c"]

    for (name, model), color in zip(trained_models.items(), colors):
        if hasattr(model, "predict_proba"):
            RocCurveDisplay.from_estimator(model, X_val, y_val, ax=ax,
                                           name=name, color=color, alpha=0.8)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    ax.set_title("ROC Curves – All Models", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(VISUALS_DIR, "08_roc_curves.png"), dpi=150)
    plt.close(fig)
    print(f"  • ROC curves saved → visuals/08_roc_curves.png")


# ── Run Task 3 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  TASK 3: Model Training & Evaluation")
    print("=" * 60)

    X_train, X_val, X_test, y_train, y_val, y_test = load_features()
    print(f"  Loaded features: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

    results_df, trained_models = train_and_evaluate(
        X_train, X_val, X_test, y_train, y_val, y_test
    )

    print("\n" + results_df.to_string(index=False))

    plot_model_comparison(results_df)
    plot_confusion_matrices(trained_models, X_val, y_val)
    plot_roc_curves(trained_models, X_val, y_val)

    # Save all trained models
    for name, model in trained_models.items():
        fname = name.lower().replace(" ", "_") + ".pkl"
        joblib.dump(model, os.path.join(MODELS_DIR, fname))
    print(f"\n  All models saved → {MODELS_DIR}")

    print("\n✅ Task 3 Complete!\n")
