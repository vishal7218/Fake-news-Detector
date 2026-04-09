# 🕵️ Fake News Detector — ML Project

An end-to-end machine learning system that classifies news articles as **Real** or **Fake** using NLP and supervised learning algorithms.

---

## 📁 Project Structure

```
ML PROJECT/
├── run_pipeline.py          # Master script — runs all tasks
├── requirements.txt         # Python dependencies
├── TASKS.md                 # Task breakdown
├── README.md                # This file
├── src/
│   ├── data_loader.py       # Task 1: Data pipeline & EDA
│   ├── feature_engineering.py  # Task 2: NLP preprocessing & features
│   ├── model_training.py    # Task 3: Multi-model training & evaluation
│   ├── model_optimization.py   # Task 4: Tuning & final selection
│   └── app.py               # Task 5: Flask web app & REST API
├── data/
│   ├── raw/                 # Raw dataset
│   └── processed/           # Train/val/test splits + feature matrices
├── models/                  # Saved models, vectorizers, reports
└── visuals/                 # EDA charts, comparison plots, ROC curves
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger'); nltk.download('averaged_perceptron_tagger_eng'); nltk.download('vader_lexicon')"
```

### 2. Run the full pipeline (Tasks 1–4)
```bash
python run_pipeline.py
```

### 3. Launch the web app (Task 5)
```bash
python run_pipeline.py --app
# or directly:
python src/app.py
```
Then open **http://127.0.0.1:5000** in your browser.

---

## 📋 Task Breakdown

| Task | Description | Script |
|------|-------------|--------|
| **Task 1** | Data generation, EDA, cleaning, 70/15/15 split | `data_loader.py` |
| **Task 2** | Text cleaning, TF-IDF, linguistic features | `feature_engineering.py` |
| **Task 3** | Train 5 models, 5-fold CV, evaluation charts | `model_training.py` |
| **Task 4** | Hyperparameter tuning, ensemble, final model | `model_optimization.py` |
| **Task 5** | Flask web app + REST API | `app.py` |

---

## 🤖 Models Trained

- Logistic Regression
- Naive Bayes (Multinomial)
- Random Forest
- Linear SVM (Calibrated)
- XGBoost
- Voting Ensemble (Tuned LR + XGB + RF)

---

## 📊 Evaluation Metrics

- Accuracy, Precision, Recall, F1-Score, AUC-ROC
- 5-fold Stratified Cross-Validation
- Confusion Matrices & ROC Curves

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/predict` | Classify a single article |
| `POST` | `/batch-predict` | Classify multiple articles |
| `GET`  | `/model-info` | Get model metadata & performance |

### Example API call:
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "According to officials, the new bill allocates funding for infrastructure."}'
```

---

## 📈 Features Extracted

- **TF-IDF** (10,000 unigram + bigram features)
- **Sentiment** (VADER compound, positive, negative, neutral)
- **Writing Style** (CAPS ratio, exclamation count, sentence length)
- **POS Distribution** (noun, verb, adjective ratios)
- **Clickbait Detection** (keyword pattern matching)

---

*Built as an ML project based on the Fake News Detector PRD.*
