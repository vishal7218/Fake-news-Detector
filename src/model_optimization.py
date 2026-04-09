"""
Task 4: Model Optimization & Final Selection
==============================================
Hyperparameter tuning on best models, error analysis,
ensemble exploration, final test-set evaluation, and
serialization of the production model.
"""

import os, warnings, json
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from scipy.sparse import load_npz

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, VotingClassifier,
                               GradientBoostingClassifier)
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report,
                             confusion_matrix)
from xgboost import XGBClassifier

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
VISUALS_DIR = os.path.join(BASE_DIR, "visuals")


# ── Load cached features ──────────────────────────────────────────────
def load_features():
    X_train = load_npz(os.path.join(PROCESSED_DIR, "X_train.npz"))
    X_val   = load_npz(os.path.join(PROCESSED_DIR, "X_val.npz"))
    X_test  = load_npz(os.path.join(PROCESSED_DIR, "X_test.npz"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    y_val   = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))
    y_test  = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── 1. Hyperparameter tuning ─────────────────────────────────────────
def tune_top_models(X_train, y_train):
    """RandomizedSearchCV on Logistic Regression and XGBoost."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tuned = {}

    # ── Logistic Regression ──
    print("\n  Tuning Logistic Regression …")
    lr_params = {
        "C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
        "solver": ["lbfgs", "liblinear"],
        "penalty": ["l2"],
    }
    lr_search = RandomizedSearchCV(
        LogisticRegression(max_iter=1000, random_state=42),
        lr_params, n_iter=10, cv=cv, scoring="f1",
        random_state=42, n_jobs=-1, verbose=0
    )
    lr_search.fit(X_train, y_train)
    tuned["Logistic Regression (Tuned)"] = lr_search.best_estimator_
    print(f"    Best params: {lr_search.best_params_}  |  Best F1: {lr_search.best_score_:.4f}")

    # ── XGBoost ──
    print("  Tuning XGBoost …")
    xgb_params = {
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 6, 8, 10],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5],
    }
    xgb_search = RandomizedSearchCV(
        XGBClassifier(use_label_encoder=False, eval_metric="logloss",
                      verbosity=0, random_state=42),
        xgb_params, n_iter=20, cv=cv, scoring="f1",
        random_state=42, n_jobs=-1, verbose=0
    )
    xgb_search.fit(X_train, y_train)
    tuned["XGBoost (Tuned)"] = xgb_search.best_estimator_
    print(f"    Best params: {xgb_search.best_params_}  |  Best F1: {xgb_search.best_score_:.4f}")

    return tuned


# ── 2. Ensemble model ────────────────────────────────────────────────
def build_ensemble(X_train, y_train, tuned_models):
    """Soft-voting ensemble of the top tuned models + Random Forest."""
    print("\n  Building Voting Ensemble …")

    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    estimators = [
        ("lr", tuned_models["Logistic Regression (Tuned)"]),
        ("xgb", tuned_models["XGBoost (Tuned)"]),
        ("rf", rf),
    ]

    ensemble = VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)
    ensemble.fit(X_train, y_train)
    print("    Ensemble trained.")
    return ensemble


# ── 3. Final evaluation on TEST set ──────────────────────────────────
def final_evaluation(models_dict, X_test, y_test):
    """Evaluate all candidate models on held-out test set."""
    print("\n  ── Final Test-Set Evaluation ──")
    rows = []

    for name, model in models_dict.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec  = recall_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred)
        auc  = roc_auc_score(y_test, y_proba) if y_proba is not None else 0.0

        rows.append({"Model": name, "Accuracy": acc, "Precision": prec,
                      "Recall": rec, "F1": f1, "AUC_ROC": auc})
        print(f"    {name:35s}  Acc={acc:.4f}  F1={f1:.4f}  AUC={auc:.4f}")

    return pd.DataFrame(rows)


# ── 4. Error analysis ────────────────────────────────────────────────
def error_analysis(model, X_test, y_test):
    """Analyse misclassified samples."""
    y_pred = model.predict(X_test)
    errors = np.where(y_pred != y_test)[0]
    n_errors = len(errors)
    n_total = len(y_test)

    # False positives (Fake classified as Real) and false negatives
    fp = np.sum((y_pred == 1) & (y_test == 0))
    fn = np.sum((y_pred == 0) & (y_test == 1))

    print(f"\n  ── Error Analysis ──")
    print(f"    Total errors   : {n_errors} / {n_total} ({100*n_errors/n_total:.2f}%)")
    print(f"    False Positives: {fp} (Fake predicted as Real)")
    print(f"    False Negatives: {fn} (Real predicted as Fake)")

    return {"total_errors": int(n_errors), "false_positives": int(fp),
            "false_negatives": int(fn), "error_rate": round(n_errors/n_total, 4)}


# ── 5. Save final model & report ─────────────────────────────────────
def save_best_model(models_dict, results_df, error_info, X_test, y_test):
    """Select best model by F1 and save."""
    best_name = results_df.sort_values("F1", ascending=False).iloc[0]["Model"]
    best_model = models_dict[best_name]

    # Save model
    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    joblib.dump(best_model, model_path)

    # Save report
    y_pred = best_model.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=["Fake", "Real"], output_dict=True)

    model_report = {
        "best_model": best_name,
        "test_metrics": results_df[results_df["Model"] == best_name].iloc[0].to_dict(),
        "classification_report": report,
        "error_analysis": error_info,
    }

    report_path = os.path.join(MODELS_DIR, "model_report.json")
    with open(report_path, "w") as f:
        json.dump(model_report, f, indent=2, default=str)

    print(f"\n  ★ Best model: {best_name}")
    print(f"    Saved → {model_path}")
    print(f"    Report → {report_path}")

    # ── Visualization: final confusion matrix ──
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", ax=ax,
                xticklabels=["Fake", "Real"], yticklabels=["Fake", "Real"],
                annot_kws={"fontsize": 16})
    ax.set_title(f"Best Model: {best_name}\nTest Set Confusion Matrix",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_xlabel("Predicted", fontsize=12)
    plt.tight_layout()
    fig.savefig(os.path.join(VISUALS_DIR, "09_best_model_cm.png"), dpi=150)
    plt.close(fig)

    # ── Visualization: final comparison bar chart ──
    fig, ax = plt.subplots(figsize=(10, 5))
    metrics = ["Accuracy", "Precision", "Recall", "F1", "AUC_ROC"]
    x = np.arange(len(results_df))
    width = 0.15
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336"]
    for i, (m, c) in enumerate(zip(metrics, colors)):
        ax.bar(x + (i-2)*width, results_df[m], width, label=m, color=c, edgecolor="black", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Model"], fontsize=8, rotation=15, ha="right")
    ax.set_ylim(0.7, 1.05)
    ax.set_title("Final Test-Set Performance – All Candidates", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(VISUALS_DIR, "10_final_comparison.png"), dpi=150)
    plt.close(fig)

    return best_name, best_model


# ── Run Task 4 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  TASK 4: Model Optimization & Final Selection")
    print("=" * 60)

    X_train, X_val, X_test, y_train, y_val, y_test = load_features()

    # Step 1: Tune
    tuned = tune_top_models(X_train, y_train)

    # Step 2: Ensemble
    ensemble = build_ensemble(X_train, y_train, tuned)

    # Collect all candidates
    all_models = {**tuned, "Voting Ensemble": ensemble}

    # Step 3: Final evaluation
    results_df = final_evaluation(all_models, X_test, y_test)

    # Step 4: Error analysis on best
    best_name_prelim = results_df.sort_values("F1", ascending=False).iloc[0]["Model"]
    error_info = error_analysis(all_models[best_name_prelim], X_test, y_test)

    # Step 5: Save
    best_name, best_model = save_best_model(all_models, results_df, error_info, X_test, y_test)

    print("\n✅ Task 4 Complete!\n")
