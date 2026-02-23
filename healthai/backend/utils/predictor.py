"""
HealthAI - Prediction Engine
Loads trained ML model and provides disease prediction with explanations.
"""

import json
import pickle
import os
import numpy as np

_BASE = os.path.join(os.path.dirname(__file__), "..", "ml")

_model = None
_label_encoder = None
_disease_data = None


def _load_artifacts():
    global _model, _label_encoder, _disease_data
    if _model is None:
        with open(os.path.join(_BASE, "model.pkl"), "rb") as f:
            _model = pickle.load(f)
        with open(os.path.join(_BASE, "label_encoder.pkl"), "rb") as f:
            _label_encoder = pickle.load(f)
        with open(os.path.join(_BASE, "disease_data.json")) as f:
            _disease_data = json.load(f)
    return _model, _label_encoder, _disease_data


def predict_diseases(symptoms: list, top_n: int = 3) -> dict:
    """
    Predict diseases from list of symptoms.
    
    Args:
        symptoms: List of standardized symptom strings
        top_n: Number of top predictions to return
    
    Returns:
        Full prediction result with confidence, severity, precautions, XAI
    """
    model, le, disease_data = _load_artifacts()
    
    if not symptoms:
        return {"error": "No symptoms provided", "predictions": []}
    
    # Create symptom text for model
    symptom_text = " ".join(symptoms)
    
    # Get predictions
    try:
        proba = model.predict_proba([symptom_text])[0]
        top_indices = np.argsort(proba)[::-1][:top_n]
        
        predictions = []
        for idx in top_indices:
            disease_name = le.classes_[idx]
            confidence = float(proba[idx])
            
            if confidence < 0.01:  # Skip very low confidence
                continue
            
            disease_info = disease_data.get(disease_name, {})
            disease_symptoms = disease_info.get("symptoms", [])
            
            # Find matched symptoms (XAI)
            matched = [s for s in symptoms if s in disease_symptoms]
            
            predictions.append({
                "disease": disease_name,
                "confidence": round(confidence * 100, 1),
                "severity": disease_info.get("severity", "Medium"),
                "matched_symptoms": matched,
                "all_disease_symptoms": disease_symptoms,
                "precautions": disease_info.get("precautions", []),
                "home_care": disease_info.get("home_care", True),
                "emergency_signs": disease_info.get("emergency_signs", []),
                "symptom_coverage": round(len(matched) / max(len(disease_symptoms), 1) * 100, 1)
            })
        
        if not predictions:
            return {"error": "Could not determine disease", "predictions": []}
        
        top_pred = predictions[0]
        
        # Determine overall severity
        severity = top_pred["severity"]
        
        # Emergency detection
        emergency_alert = False
        emergency_symptoms = []
        for pred in predictions[:2]:
            for esign in pred.get("emergency_signs", []):
                for sym in symptoms:
                    if esign.lower() in sym.lower() or sym.lower() in esign.lower():
                        emergency_alert = True
                        emergency_symptoms.append(esign)
        
        # Generate XAI explanation
        explanation = _generate_explanation(top_pred, symptoms)
        
        return {
            "predictions": predictions,
            "top_disease": top_pred["disease"],
            "top_confidence": top_pred["confidence"],
            "severity": severity,
            "emergency_alert": emergency_alert,
            "emergency_symptoms": list(set(emergency_symptoms)),
            "explanation": explanation,
            "input_symptoms": symptoms,
            "symptom_count": len(symptoms)
        }
    
    except Exception as e:
        return {"error": str(e), "predictions": []}


def _generate_explanation(top_pred: dict, input_symptoms: list) -> dict:
    """Generate simple, user-friendly XAI explanation."""
    disease = top_pred["disease"]
    matched = top_pred["matched_symptoms"]
    confidence = top_pred["confidence"]
    severity = top_pred["severity"]
    
    # Determine confidence description
    if confidence >= 80:
        conf_desc = "high"
        conf_text = f"The model is highly confident ({confidence}%) this matches {disease}."
    elif confidence >= 50:
        conf_desc = "moderate"
        conf_text = f"The model has moderate confidence ({confidence}%) this could be {disease}."
    else:
        conf_desc = "low"
        conf_text = f"The model has low confidence ({confidence}%). Please consult a doctor for proper diagnosis."
    
    # Key symptoms that drove the prediction
    key_symptoms = matched[:5] if matched else input_symptoms[:3]
    
    severity_colors = {"Low": "green", "Medium": "orange", "High": "red"}
    
    return {
        "confidence_description": conf_desc,
        "confidence_text": conf_text,
        "key_symptoms": key_symptoms,
        "severity_color": severity_colors.get(severity, "orange"),
        "reasoning": f"Based on {len(matched)} of your {len(input_symptoms)} reported symptoms matching known patterns for {disease}.",
        "matched_count": len(matched),
        "total_input": len(input_symptoms)
    }
