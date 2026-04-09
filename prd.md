# 📄 Product Requirements Document (PRD) — Fake News Detector

## 1. Project Identity
- **Project Name:** Fake News Detector / Real-Time Fact-Checking System
- **Version:** 1.0 (Pivot: Real-Time Verification)
- **Status:** Active Development
- **Date:** February 17, 2026
- **Primary Objective:** Build an intelligent, scalable, and interpretable system to classify news articles and claims as "Real" or "Fake" using advanced Machine Learning and NLP.

---

## 2. Executive Summary
The **Fake News Detector** is a dual-layered verification system. It combines a **Machine Learning Classifier** (trained on historical datasets) with a **Real-Time Fact-Checking Module** (leveraging web search and NLP expansion). By analyzing linguistic patterns, sentiment, and corroborating evidence from the web, the system provides users with a definitive verdict on the truthfulness of any claim or article.

---

## 3. Problem Statement & Goals
### 3.1 The Problem
In the digital age, misinformation spreads faster than manual fact-checking can scale. Users lack accessible tools to verify the authenticity of claims in real-time, leading to the rapid proliferation of "fake news."

### 3.2 Strategic Goals
- **Accuracy:** Achieve ≥90% accuracy across benchmark datasets.
- **Speed:** Provide results in near real-time (< 2 seconds for classification).
- **Interpretability:** Explain *why* a claim is flag as fake using feature importance and evidence links.
- **Real-Time Pivot:** Expand simple claims into context-rich paragraphs for more effective web search verification.

---

## 4. Target Users
- **General Public:** Verifying social media claims or news snippets.
- **Journalists:** Rapid source verification and cross-referencing.
- **Content Moderators:** First-pass automated filtering of flagged content.
- **Educators/Researchers:** Studying patterns of misinformation.

---

## 5. Functional Requirements

### 5.1 Core ML Features
- **Binary Classification:** Verdicts of "Real" or "Fake".
- **Confidence Scoring:** 0-100% probability metrics.
- **Explainability:** Visualization of key linguistic markers (sentiment, punctuation, capitalization) that influenced the model.

### 5.2 NLP Expansion & Fact-Checking
- **Contextual Expansion:** Uses spaCy to expand a short claim into a detailed paragraph for better search relevance.
- **Automated Web Search:** Integrates with **SerpApi** (Google Search) to find corroborating or refuting articles.
- **Semantic Similarity:** Compares the input claim against search results to determine truthfulness.

### 5.3 Interface & API
- **Web UI:** A modern, glassmorphic dashboard for pasting text or URLs.
- **Evidence List:** Displaying links and snippets from search results that support the verdict.
- **REST API:** Endpoints for `/predict`, `/predict-url`, and `/model-info`.

---

## 6. Technical Requirements

### 6.1 Technology Stack
- **Language:** Python 3.10+
- **Machine Learning:** Scikit-Learn (Logistic Regression, Random Forest, SVM), XGBoost.
- **NLP:** NLTK (VADER Sentiment), spaCy (`en_core_web_sm`), TF-IDF.
- **Backend:** Flask, python-dotenv, Requests.
- **Frontend:** Vanilla HTML5, CSS3 (Flexbox/Grid), JavaScript (ES6+ Fetch).
- **APIs:** SerpApi (Google Search).
- **Storage:** Joblib (Model Serialization), CSV (Dataset storage).

### 6.2 Data Pipeline
- **Dataset:** 20,000+ labeled articles (balanced).
- **Splits:** 70% Training, 15% Validation, 15% Testing.
- **Preprocessing:** Stopword removal, Lemmatization, POS Tagging, Named Entity Recognition (NER).

---

## 7. System Architecture
1. **User Input:** Text/URL submitted via Web UI.
2. **Preprocessing:** Text cleaning and feature extraction (NLP).
3. **ML Prediction:** Static model predicts based on writing style.
4. **Real-Time Fact-Check:**
   - Claim is expanded for context.
   - Web search retrieves live information.
   - Similarity analysis provides the final "Live Verdict".
5. **Output:** Aggregated result displayed with confidence and evidence.

---

## 8. Success Metrics
| Metric | Minimum Target | Desired Target |
| :--- | :--- | :--- |
| **Accuracy** | 90% | 95% |
| **F1-Score** | 88% | 93% |
| **Inference Time** | < 2.0s | < 1.0s |
| **Search Relevance** | 80% (top 3 results) | 95% |

---

## 9. Deployment & Workflow
- **Local Dev:** `npm run dev` or `python src/app.py`.
- **Packaging:** Requirements listed in `requirements.txt`.
- **Workflow:** Dedicated `.agent/workflows/fact-check-workflow.md` for real-time news verification.

---

## 10. Future Roadmap
- **Multi-language Support:** Expanding beyond English.
- **Multimedia Detection:** Deepfake image/video analysis.
- **Browser Extension:** Real-time checking on social media feeds.
- **Source Credibility:** Scoring the history of specific news domains.
