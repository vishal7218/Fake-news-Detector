# System Architecture: TruthSeeker

TruthSeeker is an AI-powered fake news detection system that combines Machine Learning style-analysis with real-time factual verification.

## High-Level Architecture Diagram

```mermaid
graph TD
    %% User Interfaces
    User([User / Browser])
    
    %% Deployment Infrastructure
    subgraph Render Cloud [Render Cloud Platform]
        subgraph Docker [Docker Container]
            Gunicorn([Gunicorn WSGI Server])
            Flask[[Flask Backend API]]
            
            subgraph Feature Extraction [NLP & Feature Extraction]
                Tesseract[Tesseract OCR]
                NLTK[NLTK / SpaCy]
                TFIDF[TF-IDF Vectorizer]
                LingFeat[Linguistic Features]
            end
            
            subgraph ML [Machine Learning Model]
                LogReg[Logistic Regression Model]
            end
            
            subgraph Verification [Fact Checking Module]
                Expander[Claim Expander]
                Matcher[Similarity Matcher]
            end
        end
    end

    %% External APIs & Data Sources
    SerpApi((SerpApi))
    NewsWebsites((News Websites))
    FactCheckers((Fact Checking Sites))

    %% User Interactions
    User -- "Paste Text\n/predict" --> Gunicorn
    User -- "Provide URL\n/predict-url" --> Gunicorn
    User -- "Upload Image\n/predict-image" --> Gunicorn

    %% Internal Data Flow
    Gunicorn --> Flask
    Flask --> Tesseract
    Flask --> TFIDF
    Flask --> LingFeat
    LingFeat --> NLTK
    TFIDF --> LogReg
    LingFeat --> LogReg
    
    Flask --> Expander
    Expander --> SerpApi
    SerpApi -. "Query Results" .-> Matcher
    Matcher --> Flask
    
    %% External Data Flow
    Flask -- "Scrape URL" --> NewsWebsites
    SerpApi -- "Search" --> FactCheckers
```

## System Components

### 1. Frontend Interface (Browser)
- Built using native HTML, Vanilla CSS, and JavaScript.
- Provides a futuristic "Glassmorphism" UI with dark mode and dynamic animations.
- Interacts with the backend via REST API endpoints (`/predict`, `/predict-url`, `/predict-image`).

### 2. Backend Server (Flask + Gunicorn)
- **Gunicorn**: Serves the application robustly in production, capable of handling concurrent requests.
- **Flask**: Exposes the REST API and routes traffic to the appropriate machine learning or extraction modules.

### 3. Data Extraction Layer
- **Tesseract OCR**: Extracts raw text from uploaded images.
- **BeautifulSoup4**: Scrapes and parses headline/body text from provided news URLs.

### 4. NLP & Feature Engineering Layer
- **SpaCy & NLTK**: Processes text to extract linguistic markers (sentiment, POS tags, sentence complexity).
- **TF-IDF Vectorizer**: Converts the cleaned text into a sparse matrix representing word frequencies and patterns.

### 5. Machine Learning Layer
- **Logistic Regression Model**: Trained on thousands of news articles. Analyzes the TF-IDF and Linguistic features to generate a "Style Prediction" (Real vs Fake based on writing style).

### 6. Factual Verification Module
- **Claim Expander**: Uses NLP techniques to generate intelligent search queries based on the input text.
- **SerpApi Integration**: Queries Google Search in real-time to find similar articles.
- **Similarity Matcher**: Compares the input text against search results. If trusted fact-checkers (e.g., Snopes, PolitiFact) explicitly refute the claim, it overrides the ML style prediction.

### 7. Deployment Environment
- **Docker**: Encapsulates the Python environment, ML models, and system packages (Tesseract) into a reproducible container.
- **Render**: Hosts the Docker container, automatically building and deploying from the `main` branch of the GitHub repository.
