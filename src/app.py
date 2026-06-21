"""
Task 5: Flask Web Application & REST API
==========================================
Serves the trained model via a modern web UI and REST endpoints.
"""

import os, sys, json, time
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from dotenv import load_dotenv
import requests
from bs4 import BeautifulSoup
import pytesseract
from PIL import Image
import io

# Fix encoding on Windows
if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding='utf-8')

import shutil
import os

# â”€â”€ Environment & Paths â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
load_dotenv()
SERPAPI_KEY = os.getenv("SERPAPI_KEY")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

# â”€â”€ Tesseract Configuration â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Try to find tesseract executable in common paths
def find_tesseract():
    # Check if in PATH first
    if shutil.which("tesseract"):
        return shutil.which("tesseract")
        
    # Check common Windows installation paths
    common_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files\New folder\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe")
    ]
    
    for path in common_paths:
        if os.path.exists(path):
            return path
    return None

tesseract_path = find_tesseract()
if tesseract_path:
    print(f"  [Tesseract] Found at: {tesseract_path}")
    pytesseract.pytesseract.tesseract_cmd = tesseract_path
else:
    print("  [Tesseract] Not found in common paths. OCR features may fail.")

from feature_engineering import clean_text, extract_linguistic_features
from expansion import elaborate_claim, generate_search_queries

# â”€â”€ Load artefacts â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
model = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
tfidf = joblib.load(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
ling_cols = joblib.load(os.path.join(MODELS_DIR, "ling_feature_names.pkl"))

# Try to load model report
report_path = os.path.join(MODELS_DIR, "model_report.json")
model_report = {}
if os.path.exists(report_path):
    with open(report_path) as f:
        model_report = json.load(f)

app = Flask(__name__)
CORS(app)


# â”€â”€ Factual Verification (NLP + Search) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def compare_information(input_claim: str, search_results: list) -> dict:
    """
    Compares the input claim against search snippets using NLP similarity
    and keyword matching to determine factual alignment.
    """
    if not search_results:
        return {"consensus": "Unknown", "score": 0, "reason": "No data found for comparison."}
    
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm")
    except:
        nlp = None

    input_doc = nlp(input_claim.lower()) if nlp else None
    input_keywords = set([t.text for t in input_doc if not t.is_stop and t.pos_ in ["NOUN", "PROPN", "VERB"]]) if nlp else set(input_claim.lower().split())

    corroborating = 0
    refuting = 0
    neutral = 0
    
    reputable_sources = ["reuters.com", "apnews.com", "bbc.com", "nytimes.com", 
                         "theguardian.com", "snopes.com", "politifact.com"]
    fake_markers = ["fake", "hoax", "misleading", "false", "untrue", "debunked", "incorrect"]
    
    evidence_found = []

    for r in search_results:
        snippet = r.get("snippet", "").lower()
        title = r.get("title", "").lower()
        link = r.get("link", "").lower()
        text = title + " " + snippet
        
        # Check source reputation
        is_reputable = any(src in link for src in reputable_sources)
        
        # Check for debunking - require stronger signals for fact checks to avoid false positives
        is_fact_check_domain = any(fc in link for fc in ["snopes.com", "politifact.com", "factcheck.org", "reuters.com/fact-check", "apnews.com/hub/fact-check"])
        if is_fact_check_domain and any(marker in text for marker in fake_markers):
            refuting += 2 if is_reputable else 1
            evidence_found.append(f"Refuted by {link}")
            continue
        elif any(marker in text for marker in ["viral fake", "debunked", "hoax"]):
            refuting += 2 if is_reputable else 1
            evidence_found.append(f"Refuted by {link}")
            continue

        # Check for corroboration (keyword overlap)
        if nlp:
            res_doc = nlp(text)
            res_keywords = set([t.text for t in res_doc if not t.is_stop and t.pos_ in ["NOUN", "PROPN", "VERB"]])
            overlap = len(input_keywords.intersection(res_keywords))
            threshold = len(input_keywords) * 0.4
        else:
            # Fallback overlap
            res_keywords = set(text.split())
            # filter short words
            res_keywords = {w for w in res_keywords if len(w) > 3}
            input_kw = {w for w in input_keywords if len(w) > 3}
            overlap = len(input_kw.intersection(res_keywords))
            threshold = len(input_kw) * 0.2

        if overlap > threshold and threshold > 0: # Significant overlap
            corroborating += 2 if is_reputable else 1
            evidence_found.append(f"Corroborated by {link}")
        else:
            neutral += 1

    if corroborating > refuting:
        consensus = "Likely True"
        explanation = "Information found on the web largely corroborates this claim."
    elif refuting > corroborating:
        consensus = "Likely Fake"
        explanation = "Search results contain specific labels or reports refuting this claim."
    else:
        consensus = "Unverified"
        explanation = "Found in search results but no clear corroboration or refutation from reliable sources."

    return {
        "consensus": consensus,
        "explanation": explanation,
        "evidence": evidence_found[:3]
    }

def fact_check_via_search(text: str) -> dict:
    """Use SerpApi + NLP Expansion to check if news exists in reputable sources."""
    if not SERPAPI_KEY:
        return {"status": "error", "message": "SerpApi Key not configured."}

    # Step 1: Expand Sentence
    elaborated_paragraph = elaborate_claim(text)
    queries = generate_search_queries(text)
    
    print(f"  [NLP] Expanded claim: {elaborated_paragraph[:100]}...")
    print(f"  [Search] Using queries: {queries}")

    try:
        import requests
        all_results = []
        # Use top 2 queries for broader search
        for query in queries[:2]:
            params = {
                "q": query,
                "api_key": SERPAPI_KEY,
                "engine": "google",
                "num": 4
            }
            response = requests.get("https://serpapi.com/search", params=params, timeout=10)
            data = response.json()
            all_results.extend(data.get("organic_results", []))

        if not all_results:
            return {
                "verdict": "Unknown",
                "explanation": "No search results found for this claim.",
                "sources": [],
                "expansion": elaborated_paragraph
            }

        # Step 2: Compare Input vs Search Results
        comp = compare_information(text, all_results)

        return {
            "verdict": comp["consensus"],
            "explanation": comp["explanation"],
            "sources": [{"title": r.get("title"), "link": r.get("link")} for r in all_results[:4]],
            "expansion": elaborated_paragraph,
            "evidence": comp["evidence"]
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}


# â”€â”€ Text Extraction Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def extract_text_from_url(url: str) -> dict:
    """Extracts headline and body text from a news URL."""
    try:
        # 1. Simple fetch
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        # 2. Parse HTML
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # 3. Extract Metadata
        title = soup.title.string if soup.title else ""
        h1 = soup.find('h1')
        headline = h1.get_text().strip() if h1 else title
        
        # 4. Extract Body
        paragraphs = soup.find_all('p')
        body_text = " ".join([p.get_text().strip() for p in paragraphs])
        
        # 5. Check for known domains
        domain = url.split("//")[-1].split("/")[0].lower()
        is_satire = any(x in domain for x in ["theonion.com", "babylonbee.com", "clickhole.com", "duffelblog.com"])
        is_fact_check = any(x in domain for x in ["snopes.com", "politifact.com", "factcheck.org"])
        
        return {
            "headline": headline,
            "text": (headline + ". " + body_text)[:5000], # Limit for model
            "is_satire": is_satire,
            "is_fact_check": is_fact_check,
            "domain": domain
        }
    except Exception as e:
        return {"error": str(e)}

def extract_text_from_image(image_bytes) -> str:
    """Extracts text from an image using OCR."""
    try:
        image = Image.open(io.BytesIO(image_bytes))
        # Attempt OCR
        text = pytesseract.image_to_string(image)
        return text.strip()
    except Exception as e:
        if "tesseract is not installed" in str(e).lower():
            return "ERROR: Tesseract OCR is not installed on this server. Please install it to analyze images."
        return f"Error processing image: {str(e)}"

# â”€â”€ Prediction helper â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def predict_article(text: str, check_fact=False) -> dict:
    """Run full pipeline on raw text and return prediction."""
    t0 = time.time()

    # Clean
    cleaned = clean_text(text)

    # TF-IDF
    tfidf_vec = tfidf.transform([cleaned])

    # Linguistic features
    ling_feats = extract_linguistic_features(text)
    ling_arr = np.array([[ling_feats[c] for c in ling_cols]])

    from scipy.sparse import hstack, csr_matrix
    X = hstack([tfidf_vec, csr_matrix(ling_arr)])

    # Predict
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else [0.5, 0.5]

    elapsed = time.time() - t0

    # Top indicators
    indicators = []
    if ling_feats["clickbait_count"] > 0:
        indicators.append(f"Clickbait phrases detected: {ling_feats['clickbait_count']}")
    if ling_feats["all_caps_ratio"] > 0.1:
        indicators.append(f"High ALL-CAPS usage: {ling_feats['all_caps_ratio']:.1%}")
    if ling_feats["n_exclamation"] > 3:
        indicators.append(f"Excessive exclamation marks: {ling_feats['n_exclamation']}")
    if ling_feats["sentiment_neg"] > 0.3:
        indicators.append(f"High negative sentiment: {ling_feats['sentiment_neg']:.2f}")
    if ling_feats["sentiment_compound"] > 0.5:
        indicators.append("Strong positive sentiment bias")
    if ling_feats["upper_ratio"] > 0.15:
        indicators.append(f"Unusual capitalization: {ling_feats['upper_ratio']:.1%}")
    if ling_feats["avg_sentence_len"] < 8:
        indicators.append("Very short sentences (low complexity)")
    if not indicators:
        if pred == 1:
            indicators.append("Writing style consistent with legitimate journalism")
            indicators.append("Neutral tone and factual language")
        else:
            indicators.append("Sensationalist language patterns detected")

    # Factual check
    fact_result = None
    if check_fact:
        fact_result = fact_check_via_search(text)

    confidence = round(float(max(proba)) * 100, 1)
    confidence_real = round(float(proba[1]) * 100, 1)
    confidence_fake = round(float(proba[0]) * 100, 1)

    # Use Factual Verdict to override style prediction if appropriate
    final_prediction = "Real" if pred == 1 else "Fake"
    if fact_result and fact_result.get("verdict") == "Likely True":
        final_prediction = "Real"
        confidence = 100.0
        confidence_real = 100.0
        confidence_fake = 0.0
    elif fact_result and fact_result.get("verdict") == "Likely Fake":
        final_prediction = "Fake"
        confidence = 100.0
        confidence_real = 0.0
        confidence_fake = 100.0

    return {
        "prediction": final_prediction,
        "style_prediction": "Real" if pred == 1 else "Fake",
        "confidence": confidence,
        "confidence_real": confidence_real,
        "confidence_fake": confidence_fake,
        "indicators": indicators,
        "linguistic_features": {k: round(v, 4) if isinstance(v, float) else v
                                 for k, v in ling_feats.items()},
        "inference_time_ms": round(elapsed * 1000, 1),
        "fact_check": fact_result
    }


# â”€â”€ (HTML template moved to src/templates/index.html) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

# â”€â”€ dummy marker so line references below remain stable â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€






# â”€â”€ API Routes â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

@app.route("/")
def index():
    return render_template('index.html')


@app.route("/predict", methods=["POST"])
def predict():
    """POST /predict â€” classify article text and fact-check."""
    data = request.get_json(force=True)
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "Please provide article text."}), 400
    result = predict_article(text, check_fact=True)
    return jsonify(result)


@app.route("/predict-url", methods=["POST"])
def predict_url_endpoint():
    """POST /predict-url â€” fetch and analyze URL."""
    data = request.get_json(force=True)
    url = data.get("url", "")
    if not url:
        return jsonify({"error": "Please provide a valid URL."}), 400
        
    extraction = extract_text_from_url(url)
    if "error" in extraction:
        return jsonify({"error": f"Failed to fetch URL: {extraction['error']}"}), 400
        
    # Check for immediate flags
    if extraction["is_satire"]:
        return jsonify({
            "prediction": "Fake",
            "style_prediction": "Fake (Satire)",
            "confidence": 99.9,
            "confidence_real": 0.0,
            "confidence_fake": 100.0,
            "indicators": [f"Source '{extraction['domain']}' is a known satire site."],
            "fact_check": {"verdict": "Likely Fake", "explanation": "This content comes from a known satire publication."}
        })
        
    if extraction["is_fact_check"]:
        return jsonify({
            "prediction": "Real",
            "style_prediction": "Real (Fact Check)",
            "confidence": 95.0,
            "confidence_real": 100.0,
            "confidence_fake": 0.0,
            "indicators": [f"Source '{extraction['domain']}' is a reputable fact-checking organization."],
            "fact_check": {"verdict": "Likely True", "explanation": "This content comes from a verified fact-checking organization."}
        })

    # Run standard prediction on extracted text
    text_content = extraction["text"]
    if not text_content or len(text_content) < 50:
        return jsonify({"error": "Could not extract enough text from the URL to analyze."}), 400
        
    result = predict_article(text_content, check_fact=True)
    return jsonify(result)


@app.route("/predict-image", methods=["POST"])
def predict_image_endpoint():
    """POST /predict-image â€” uploaded image OCR analysis."""
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No image selected"}), 400
        
    try:
        img_bytes = file.read()
        extracted_text = extract_text_from_image(img_bytes)
        
        if extracted_text.startswith("ERROR:"):
             return jsonify({"error": extracted_text}), 500
        
        if len(extracted_text) < 20: # OCR failed or little text
             return jsonify({"error": "Could not detect enough readable text in the image."}), 400
             
        result = predict_article(extracted_text, check_fact=True)
        # Add a note that this was OCR
        result["indicators"].append("Analyzed from image text (OCR)")
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/batch-predict", methods=["POST"])
def batch_predict():
    """POST /batch-predict â€” classify multiple articles."""
    data = request.get_json(force=True)
    articles = data.get("articles", [])
    if not articles:
        return jsonify({"error": "Provide a list of articles in 'articles' field."}), 400
    results = [predict_article(a) for a in articles[:50]]  # cap at 50
    return jsonify({"results": results, "count": len(results)})


@app.route("/model-info", methods=["GET"])
def model_info():
    """GET /model-info â€” model metadata and performance."""
    return jsonify(model_report)


# â”€â”€ Main â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
if __name__ == "__main__":
    print("=" * 60)
    print("  TASK 5: Web Application & API")
    print("=" * 60)
    print(f"  Model loaded: {model_report.get('best_model', 'unknown')}")
    print(f"\n  Starting server at http://127.0.0.1:5000")
    print("=" * 60)
    app.run(debug=True, host="0.0.0.0", port=5000)
