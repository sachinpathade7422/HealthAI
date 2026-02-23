"""
HealthAI - NLP Symptom Extractor
Lightweight, no heavy NLP libraries. Uses text cleaning + keyword matching + synonym mapping.
"""

import json
import re
import os

# Load symptom data
_BASE = os.path.join(os.path.dirname(__file__), "..", "ml")


def _load_json(filename):
    with open(os.path.join(_BASE, filename)) as f:
        return json.load(f)


_SYMPTOM_SYNONYMS = None
_SYMPTOMS_LIST = None


def _get_data():
    global _SYMPTOM_SYNONYMS, _SYMPTOMS_LIST
    if _SYMPTOM_SYNONYMS is None:
        _SYMPTOM_SYNONYMS = _load_json("symptom_synonyms.json")
        _SYMPTOMS_LIST = _load_json("symptoms_list.json")
    return _SYMPTOM_SYNONYMS, _SYMPTOMS_LIST


def clean_text(text: str) -> str:
    """Clean and normalize input text."""
    text = text.lower().strip()
    # Normalize common abbreviations
    replacements = {
        "temp": "temperature",
        "freq": "frequent",
        "diff": "difficulty",
        "n/v": "nausea vomiting",
        "sob": "shortness of breath",
        "c/o": "",
        "h/o": "",
        "k/c/o": "",
        "w/": "with",
        "&": "and",
        "+": "and",
        ";": ",",
        "/": " or ",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    return text


def extract_symptoms(raw_text: str) -> dict:
    """
    Extract standardized symptoms from free text.
    
    Returns:
        {
            "matched_symptoms": list of standardized symptom names,
            "raw_text": original text,
            "cleaned_text": normalized text,
            "match_details": [{symptom, matched_phrase, confidence}]
        }
    """
    synonyms, symptoms_list = _get_data()
    
    cleaned = clean_text(raw_text)
    matched_symptoms = []
    match_details = []
    
    # Build reverse lookup: phrase -> canonical symptom
    phrase_to_symptom = {}
    for canonical, phrases in synonyms.items():
        for phrase in phrases:
            phrase_to_symptom[phrase.lower()] = canonical
    
    # Also add direct symptom names
    for sym in symptoms_list:
        if sym not in phrase_to_symptom:
            phrase_to_symptom[sym.lower()] = sym
    
    # Sort by length descending (match longer phrases first)
    sorted_phrases = sorted(phrase_to_symptom.keys(), key=len, reverse=True)
    
    text_remaining = cleaned
    
    for phrase in sorted_phrases:
        if len(phrase) < 3:  # Skip very short phrases
            continue
        
        # Use word boundary matching
        pattern = r'\b' + re.escape(phrase) + r'\b'
        if re.search(pattern, text_remaining):
            canonical = phrase_to_symptom[phrase]
            if canonical not in matched_symptoms:
                matched_symptoms.append(canonical)
                match_details.append({
                    "symptom": canonical,
                    "matched_phrase": phrase,
                    "confidence": "high" if phrase == canonical else "medium"
                })
            # Remove matched text to avoid double matching
            text_remaining = re.sub(pattern, '', text_remaining)
    
    # Fallback: direct substring match for symptoms list
    for sym in symptoms_list:
        if sym not in matched_symptoms and sym in cleaned:
            matched_symptoms.append(sym)
            match_details.append({
                "symptom": sym,
                "matched_phrase": sym,
                "confidence": "low"
            })
    
    return {
        "matched_symptoms": matched_symptoms,
        "raw_text": raw_text,
        "cleaned_text": cleaned,
        "match_details": match_details,
        "extraction_count": len(matched_symptoms)
    }


def get_all_symptoms() -> list:
    """Return all known symptom names."""
    _, symptoms_list = _get_data()
    return symptoms_list


def search_symptoms(query: str, limit: int = 10) -> list:
    """Search symptoms for autocomplete."""
    _, symptoms_list = _get_data()
    q = query.lower().strip()
    if not q:
        return symptoms_list[:limit]
    matches = [s for s in symptoms_list if q in s.lower()]
    return matches[:limit]
