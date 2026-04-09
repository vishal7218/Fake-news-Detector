import spacy
import re

# Load small spacy model for keyword/entity extraction
# Note: In a real production app, we might use a larger LLM (T5, GPT) 
# for true generative expansion, but for this local ML project, 
# we'll build a smart context expander using NLP patterns.

try:
    nlp = spacy.load("en_core_web_sm")
except:
    # Fallback if model not installed (though it should be)
    import os
    os.system("python -m spacy download en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

def elaborate_claim(sentence: str) -> str:
    """
    Expands a simple sentence into a more descriptive paragraph 
    by identifying key entities and context.
    """
    doc = nlp(sentence)
    
    # 1. Extract Entities (Who, Where, When)
    entities = [ent.text for ent in doc.ents]
    entity_types = [ent.label_ for ent in doc.ents]
    
    # 2. Extract Key Nouns/Verbs
    keywords = [token.text for token in doc if token.pos_ in ["NOUN", "PROPN", "VERB"] and not token.is_stop]
    
    # 3. Build elaborated context
    # We use a template-based expansion that mimics a detailed news lead
    
    who = ", ".join([ent for ent, t in zip(entities, entity_types) if t in ["PERSON", "ORG", "GPE"]])
    what = " ".join(keywords)
    
    elaboration = f"An investigation into the details regarding '{sentence}'. "
    
    if entities:
        elaboration += f"Key entities identified in this context include {who}. "
    
    elaboration += f"The core claims appear to center around {what}. "
    elaboration += "Additional factual verification is required to determine the authenticity of this information in current news cycles and historical records. "
    elaboration += f"We are specifically looking for corroborating reports or refutations concerning the assertion that: {sentence}."

    return elaboration

def generate_search_queries(sentence: str) -> list:
    """Generates multiple powerful search queries based on the input."""
    doc = nlp(sentence)
    
    queries = [sentence] # Base query
    
    # Entity-focused query
    if doc.ents:
        ents = " ".join([ent.text for ent in doc.ents])
        queries.append(f"{ents} news reports fact check")
        
    # Keyword-focused query
    keywords = " ".join([token.text for token in doc if token.pos_ in ["NOUN", "PROPN"] and not token.is_stop])
    if keywords:
        queries.append(f"latest information on {keywords}")
        
    return queries[:3]
