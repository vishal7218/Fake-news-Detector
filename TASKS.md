# Fake News Detector — Task Breakdown

Based on the PRD (`Fake_News_Detector_PRD.md`), the work is divided into **5 tasks**:

---

## Task 1: Project Setup & Data Pipeline
- Create project folder structure
- Download/generate the fake news dataset
- Load and explore the data (EDA)
- Clean and validate the dataset
- Create train/validation/test splits (70/15/15)

## Task 2: Text Preprocessing & Feature Engineering
- Build text cleaning pipeline (lowercase, remove HTML, punctuation, stopwords, lemmatization)
- Extract TF-IDF features
- Engineer linguistic features (sentiment, readability, POS patterns)
- Engineer writing style features (sentence complexity, capitalization, punctuation usage)

## Task 3: Model Training & Evaluation
- Train multiple models: Logistic Regression, Naive Bayes, Random Forest, SVM, XGBoost
- Evaluate each with: Accuracy, Precision, Recall, F1-Score, AUC-ROC
- 5-fold cross-validation with stratified sampling
- Generate comparison table & visualizations

## Task 4: Model Optimization & Final Selection
- Hyperparameter tuning (GridSearch/RandomSearch) on top models
- Error analysis on misclassified samples
- Ensemble exploration
- Select and serialize the best model (.pkl)
- Generate final model report

## Task 5: Web Application & API
- Build Flask backend with REST API endpoints
- Create a modern, premium web UI for article classification
- Integrate the trained model for real-time predictions
- Add confidence scores & feature importance explanations
- Complete project documentation (README)

---

**Target:** ≥90% accuracy, <2s inference, interpretable results
