
# 🛠️ Tech Stack: Fake News Detector

This document outlines the complete technology stack used to build the **Fake News Detector** application, covering Machine Learning, NLP, Backend, and Frontend components.

## 🐍 Core Language & Environment

- **Python 3.10+**: The project is entirely written in Python, leveraging its extensive ecosystem for data science and web development.
- **Pip**: Dependency management for installing libraries listed in `requirements.txt`.
- **python-dotenv**: Loads environment variables (like API keys) from a `.env` file for secure configuration.

---

## 🧠 Machine Learning & Data Science

This project uses a robust ML pipeline for training, evaluation, and optimization.

| Technology | Purpose |
| :--- | :--- |
| **Why Scikit-Learn?** | Used for the entire pipeline: `TfidfVectorizer` for feature extraction, `LogisticRegression`, `RandomForest`, `SVM` for classification models, and `GridSearchCV` for hyperparameter tuning. It handles the `Pipeline` structure and cross-validation. |
| **XGBoost** | A powerful gradient boosting library used as one of the top-performing classifiers (`XGBClassifier`) for its speed and accuracy on structured data. |
| **Pandas** | The backbone for data manipulation. Used for loading datasets (`read_csv`), cleaning text columns, and managing train/test splits. |
| **NumPy** | Used for efficient numerical operations, array handling, and vector mathematics required by Scikit-Learn. |
| **Joblib** | Used for serializing (saving) and deserializing (loading) trained models (`.pkl` files) and vectorizers to disk for fast inference in the web app. |

---

## 🗣️ Natural Language Processing (NLP)

Advanced NLP techniques define the core feature engineering and innovative expansion capabilities.

| Library | Functionality |
| :--- | :--- |
| **NLTK (Natural Language Toolkit)** | - **Tokenization**: Breaking text into words/sentences.<br>- **Stopwords**: Removing common words (the, is, at).<br>- **VADER Sentiment**: `SentimentIntensityAnalyzer` for detecting positive/negative emotional tone.<br>- **WordNet**: Lemmatization (reducing words to their base form). |
| **spaCy** (`en_core_web_sm`) | - **Named Entity Recognition (NER)**: Identifies People, Organizations, and Locations in the input text.<br>- **POS Tagging**: Identifying Nouns/Verbs for keyword extraction.<br>- **Semantic Similarity**: Comparing the meaning of input claims against search results for verification. |

---

## 🌐 Backend & API

The application serves the model via a lightweight, RESTful web server.

- **Flask**: A micro-framework used to serve the web application and expose the prediction API (`/predict`, `/model-info`). It handles routing and HTTP requests.
- **Flask-CORS**: Enables Cross-Origin Resource Sharing, allowing the API to be called from different domains if needed.
- **Requests**: Used internally by the backend to make HTTP calls to external services (like the SerpApi google search) for real-time fact-checking.
- **SerpApi**: An external API service that allows the application to perform **Google Searches** programmatically to find corroborating or refuting evidence for a claim.

---

## 🎨 Frontend (User Interface)

The user interface is built for simplicity and responsiveness without heavy frontend frameworks.

- **HTML5**: semantic structure for the single-page application.
- **CSS3 (Vanilla)**: Custom styling with:
    - **Flexbox/Grid**: For layout.
    - **CSS Variables**: For consistent theming (colors, fonts).
    - **Animations**: Keyframes for loading spinners and smooth transitions.
    - **Glassmorphism**: Modern UI design with backdrop filters.
- **JavaScript (ES6+)**: Handles user interaction:
    - **Fetch API**: Asynchronously calls the Flask backend (`/predict`) without reloading the page.
    - **DOM Manipulation**: Dynamically updates the results, badges, and evidence lists based on the API response.

---

## 📊 Visualization & Analysis

Tools used to analyze model performance and explain decisions to the user.

- **Matplotlib**: Generates static charts for model evaluation (ROC curves, confusion matrices, feature importance).
- **Seaborn**: Creates aesthetic statistical graphics (e.g., distribution plots of linguistic features).
- **WordCloud**: visualizes the most frequent words in Real vs. Fake news datasets during EDA (Exploratory Data Analysis).

---

## 📂 Project Structure Overview

```
ML PROJECT/
├── src/
│   ├── app.py               # Flask Backend
│   ├── feature_engineering.py # NLP & Feature Extraction (NLTK)
│   ├── model_training.py    # ML Training (Scikit-Learn, XGBoost)
│   └── expansion.py         # Context Expansion (spaCy)
├── data/                    # CSV Datasets
├── models/                  # Saved .pkl Models (Joblib)
└── requirements.txt         # Dependency List
```
