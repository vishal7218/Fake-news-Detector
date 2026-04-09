"""
Fake News Detector — Master Pipeline
======================================
Runs Tasks 1 → 4 (data, features, training, optimization)
in sequence, then launches the Task 5 web app.

Usage:
    python run_pipeline.py          # run tasks 1-4
    python run_pipeline.py --app    # run tasks 1-4 then launch web app
"""

import os, sys, time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
sys.path.insert(0, SRC_DIR)


def run_task_1():
    print("\n" + "=" * 60)
    print("  TASK 1: Project Setup & Data Pipeline")
    print("=" * 60)
    from data_loader import generate_dataset, run_eda, clean_data, split_data
    df = generate_dataset(n_samples=20000)
    run_eda(df)
    df = clean_data(df)
    split_data(df)
    print("\n✅ Task 1 Complete!\n")


def run_task_2():
    print("\n" + "=" * 60)
    print("  TASK 2: Text Preprocessing & Feature Engineering")
    print("=" * 60)
    import pandas as pd
    import numpy as np
    from scipy.sparse import save_npz
    from feature_engineering import build_features

    PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    val_df   = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"))
    test_df  = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))

    X_train, X_val, X_test, y_train, y_val, y_test = build_features(train_df, val_df, test_df)

    save_npz(os.path.join(PROCESSED_DIR, "X_train.npz"), X_train)
    save_npz(os.path.join(PROCESSED_DIR, "X_val.npz"), X_val)
    save_npz(os.path.join(PROCESSED_DIR, "X_test.npz"), X_test)
    np.save(os.path.join(PROCESSED_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(PROCESSED_DIR, "y_val.npy"), y_val)
    np.save(os.path.join(PROCESSED_DIR, "y_test.npy"), y_test)

    print("\n✅ Task 2 Complete!\n")


def run_task_3():
    print("\n" + "=" * 60)
    print("  TASK 3: Model Training & Evaluation")
    print("=" * 60)
    from model_training import (load_features, train_and_evaluate,
                                 plot_model_comparison, plot_confusion_matrices,
                                 plot_roc_curves)
    import joblib

    X_train, X_val, X_test, y_train, y_val, y_test = load_features()
    print(f"  Loaded features: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

    results_df, trained_models = train_and_evaluate(
        X_train, X_val, X_test, y_train, y_val, y_test
    )
    print("\n" + results_df.to_string(index=False))

    plot_model_comparison(results_df)
    plot_confusion_matrices(trained_models, X_val, y_val)
    plot_roc_curves(trained_models, X_val, y_val)

    MODELS_DIR = os.path.join(BASE_DIR, "models")
    for name, model in trained_models.items():
        fname = name.lower().replace(" ", "_") + ".pkl"
        joblib.dump(model, os.path.join(MODELS_DIR, fname))

    print("\n✅ Task 3 Complete!\n")


def run_task_4():
    print("\n" + "=" * 60)
    print("  TASK 4: Model Optimization & Final Selection")
    print("=" * 60)
    from model_optimization import (load_features, tune_top_models,
                                     build_ensemble, final_evaluation,
                                     error_analysis, save_best_model)

    X_train, X_val, X_test, y_train, y_val, y_test = load_features()

    tuned = tune_top_models(X_train, y_train)
    ensemble = build_ensemble(X_train, y_train, tuned)
    all_models = {**tuned, "Voting Ensemble": ensemble}

    results_df = final_evaluation(all_models, X_test, y_test)
    best_name_prelim = results_df.sort_values("F1", ascending=False).iloc[0]["Model"]
    error_info = error_analysis(all_models[best_name_prelim], X_test, y_test)
    save_best_model(all_models, results_df, error_info, X_test, y_test)

    print("\n✅ Task 4 Complete!\n")


def run_task_5():
    print("\n" + "=" * 60)
    print("  TASK 5: Web Application & API")
    print("=" * 60)
    from app import app, model_report
    print(f"  Model loaded: {model_report.get('best_model', 'unknown')}")
    print(f"\n  🚀 Starting server at http://127.0.0.1:5000")
    print("=" * 60)
    app.run(debug=False, host="127.0.0.1", port=5000)


# ── Main ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    t_start = time.time()

    run_task_1()
    run_task_2()
    run_task_3()
    run_task_4()

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  ✅ ALL TASKS (1-4) COMPLETE in {elapsed:.1f}s")
    print(f"{'='*60}")

    if "--app" in sys.argv:
        run_task_5()
    else:
        print("\n  To launch the web app, run:")
        print("    python run_pipeline.py --app")
        print("  Or directly:")
        print("    python src/app.py\n")
