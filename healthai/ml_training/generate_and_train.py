"""
HealthAI - Disease Prediction ML Training Script
Generates synthetic training data based on Kaggle Diseases and Symptoms Dataset structure
then trains multiple classical ML models.

Dataset reference: https://www.kaggle.com/datasets/dhivyeshrk/diseases-and-symptoms-dataset

USAGE: python generate_and_train.py
Training time: < 2 minutes | RAM: < 1 GB | CPU only
"""

import json
import os
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier# type: ignore
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split # type: ignore
from sklearn.metrics import classification_report, accuracy_score # type: ignore
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# DISEASE & SYMPTOM KNOWLEDGE BASE
# Based on the Kaggle Diseases and Symptoms dataset structure
# ─────────────────────────────────────────────────────────────

DISEASE_DATA = { # type: ignore
    "Common Cold": {
        "symptoms": ["runny nose", "sneezing", "sore throat", "mild cough", "nasal congestion", "mild fever", "fatigue", "watery eyes", "headache"],
        "severity": "Low",
        "precautions": [
            "Rest and stay hydrated with warm fluids",
            "Use saline nasal drops to relieve congestion",
            "Take OTC cold medications if needed",
            "Avoid close contact with others to prevent spread",
            "Gargle warm salt water for sore throat"
        ],
        "home_care": True,
        "emergency_signs": []
    },
    "Influenza (Flu)": {
        "symptoms": ["high fever", "body aches", "muscle pain", "severe fatigue", "headache", "dry cough", "chills", "sore throat", "vomiting", "loss of appetite"],
        "severity": "Medium",
        "precautions": [
            "Rest completely and stay hydrated",
            "Take antiviral medication if prescribed within 48 hours",
            "Use fever-reducing medications (paracetamol/ibuprofen)",
            "Isolate to prevent spread",
            "Seek medical attention if symptoms worsen"
        ],
        "home_care": True,
        "emergency_signs": ["difficulty breathing", "persistent chest pain", "confusion", "severe vomiting"]
    },
    "COVID-19": {
        "symptoms": ["fever", "dry cough", "fatigue", "loss of taste", "loss of smell", "shortness of breath", "body aches", "headache", "sore throat", "nasal congestion", "diarrhea"],
        "severity": "Medium",
        "precautions": [
            "Isolate immediately and get tested",
            "Monitor oxygen saturation levels",
            "Rest and stay hydrated",
            "Follow local health authority guidelines",
            "Seek emergency care if breathing difficulty occurs"
        ],
        "home_care": True,
        "emergency_signs": ["shortness of breath", "persistent chest pain", "confusion", "bluish lips", "inability to wake up"]
    },
    "Pneumonia": {
        "symptoms": ["high fever", "productive cough", "chest pain", "shortness of breath", "rapid breathing", "chills", "fatigue", "confusion", "loss of appetite", "nausea"],
        "severity": "High",
        "precautions": [
            "Seek immediate medical attention",
            "Complete the full course of antibiotics if prescribed",
            "Rest with head elevated",
            "Use humidifier to ease breathing",
            "Monitor temperature regularly"
        ],
        "home_care": False,
        "emergency_signs": ["severe breathing difficulty", "bluish lips", "confusion", "high persistent fever", "chest pain"]
    },
    "Tuberculosis": {
        "symptoms": ["persistent cough", "blood in cough", "weight loss", "night sweats", "fever", "fatigue", "loss of appetite", "chest pain", "coughing for weeks"],
        "severity": "High",
        "precautions": [
            "Seek immediate medical evaluation",
            "Complete full TB treatment course (6-9 months)",
            "Cover mouth when coughing",
            "Ensure good ventilation in living spaces",
            "Isolate until non-infectious"
        ],
        "home_care": False,
        "emergency_signs": ["coughing blood", "severe chest pain", "difficulty breathing"]
    },
    "Hypertension": {
        "symptoms": ["headache", "dizziness", "blurred vision", "shortness of breath", "chest pain", "nosebleed", "irregular heartbeat", "fatigue", "confusion", "blood in urine"],
        "severity": "High",
        "precautions": [
            "Monitor blood pressure regularly",
            "Reduce salt intake",
            "Exercise regularly (with doctor approval)",
            "Avoid smoking and limit alcohol",
            "Take prescribed medications consistently"
        ],
        "home_care": False,
        "emergency_signs": ["severe headache", "vision changes", "chest pain", "difficulty speaking", "sudden numbness"]
    },
    "Diabetes Type 2": {
        "symptoms": ["frequent urination", "excessive thirst", "blurred vision", "slow healing wounds", "fatigue", "weight loss", "tingling hands", "tingling feet", "frequent infections", "dark skin patches"],
        "severity": "Medium",
        "precautions": [
            "Monitor blood sugar levels regularly",
            "Follow a low-sugar, balanced diet",
            "Exercise regularly",
            "Take medications as prescribed",
            "Regular foot and eye check-ups"
        ],
        "home_care": True,
        "emergency_signs": ["very high blood sugar", "confusion", "unconsciousness", "fruity breath odor"]
    },
    "Asthma": {
        "symptoms": ["wheezing", "shortness of breath", "chest tightness", "coughing at night", "difficulty breathing", "rapid breathing", "anxiety", "fatigue during exercise"],
        "severity": "Medium",
        "precautions": [
            "Always carry rescue inhaler",
            "Avoid known triggers (dust, pollen, smoke)",
            "Use prescribed controller medication daily",
            "Monitor peak flow readings",
            "Create an asthma action plan with doctor"
        ],
        "home_care": True,
        "emergency_signs": ["severe shortness of breath", "inhaler not helping", "bluish lips", "difficulty speaking full sentences"]
    },
    "Appendicitis": {
        "symptoms": ["severe abdominal pain", "pain near navel", "pain moving to lower right abdomen", "nausea", "vomiting", "fever", "loss of appetite", "abdominal swelling", "constipation", "diarrhea"],
        "severity": "High",
        "precautions": [
            "Seek emergency medical care immediately",
            "Do not eat or drink anything",
            "Do not take laxatives or apply heating pad",
            "Surgery is typically required"
        ],
        "home_care": False,
        "emergency_signs": ["severe abdominal pain", "fever with abdominal pain", "rigid abdomen"]
    },
    "Migraine": {
        "symptoms": ["severe headache", "pulsating pain", "pain one side of head", "nausea", "vomiting", "light sensitivity", "sound sensitivity", "visual disturbances", "aura", "fatigue"],
        "severity": "Medium",
        "precautions": [
            "Rest in a dark, quiet room",
            "Apply cold or warm compress to head",
            "Take prescribed migraine medication early",
            "Stay hydrated",
            "Identify and avoid personal triggers"
        ],
        "home_care": True,
        "emergency_signs": ["sudden worst headache of life", "headache with stiff neck", "headache with confusion", "headache after head injury"]
    },
    "Dengue Fever": {
        "symptoms": ["high fever", "severe headache", "eye pain", "joint pain", "muscle pain", "skin rash", "nausea", "vomiting", "mild bleeding", "fatigue", "bone pain"],
        "severity": "High",
        "precautions": [
            "Seek medical attention immediately",
            "Stay hydrated with fluids",
            "Use paracetamol only (no aspirin/ibuprofen)",
            "Monitor platelet count",
            "Rest and avoid mosquito bites"
        ],
        "home_care": False,
        "emergency_signs": ["severe abdominal pain", "persistent vomiting", "bleeding gums", "blood in stool", "rapid breathing", "extreme fatigue"]
    },
    "Malaria": {
        "symptoms": ["cyclical fever", "chills", "sweating", "headache", "nausea", "vomiting", "muscle pain", "fatigue", "rapid breathing", "rapid heart rate", "cough"],
        "severity": "High",
        "precautions": [
            "Seek immediate medical diagnosis and treatment",
            "Take full course of antimalarial drugs",
            "Stay hydrated",
            "Use mosquito nets and repellents",
            "Follow up with blood tests"
        ],
        "home_care": False,
        "emergency_signs": ["confusion", "seizures", "difficulty breathing", "jaundice", "dark urine"]
    },
    "Urinary Tract Infection": {
        "symptoms": ["burning urination", "frequent urination", "cloudy urine", "strong smelling urine", "pelvic pain", "lower abdominal pain", "blood in urine", "urge to urinate", "fever", "back pain"],
        "severity": "Medium",
        "precautions": [
            "Drink plenty of water",
            "Take prescribed antibiotics completely",
            "Urinate frequently, do not hold urine",
            "Avoid irritants like caffeine and alcohol",
            "Practice good hygiene"
        ],
        "home_care": True,
        "emergency_signs": ["high fever", "severe back/flank pain", "nausea vomiting with fever", "confusion in elderly"]
    },
    "Gastroenteritis": {
        "symptoms": ["diarrhea", "vomiting", "nausea", "stomach cramps", "abdominal pain", "fever", "headache", "muscle aches", "loss of appetite", "bloating"],
        "severity": "Low",
        "precautions": [
            "Stay hydrated with clear fluids and ORS",
            "Avoid solid foods until vomiting subsides",
            "Eat bland foods (BRAT diet) when ready",
            "Rest",
            "Practice good hand hygiene"
        ],
        "home_care": True,
        "emergency_signs": ["signs of dehydration", "blood in stool", "severe abdominal pain", "high fever", "symptoms lasting more than 3 days"]
    },
    "Anemia": {
        "symptoms": ["fatigue", "weakness", "pale skin", "shortness of breath", "dizziness", "cold hands", "cold feet", "headache", "chest pain", "rapid heartbeat", "brittle nails"],
        "severity": "Medium",
        "precautions": [
            "Take iron supplements as prescribed",
            "Eat iron-rich foods (leafy greens, legumes, red meat)",
            "Include Vitamin C to enhance iron absorption",
            "Follow up with blood tests",
            "Identify and treat underlying cause"
        ],
        "home_care": True,
        "emergency_signs": ["severe shortness of breath", "chest pain", "fainting", "heart palpitations"]
    },
    "Hypothyroidism": {
        "symptoms": ["fatigue", "weight gain", "cold intolerance", "constipation", "dry skin", "hair loss", "brittle nails", "depression", "slow heartbeat", "muscle weakness", "memory problems"],
        "severity": "Medium",
        "precautions": [
            "Take thyroid hormone replacement as prescribed",
            "Get regular thyroid function tests",
            "Eat a balanced diet",
            "Exercise regularly",
            "Inform all doctors about thyroid condition"
        ],
        "home_care": True,
        "emergency_signs": ["myxedema coma (rare)", "severe confusion", "low body temperature", "slow breathing"]
    },
    "Chickenpox": {
        "symptoms": ["itchy rash", "fluid filled blisters", "red spots", "fever", "fatigue", "loss of appetite", "headache", "scabs forming", "rash spreading all over body"],
        "severity": "Low",
        "precautions": [
            "Isolate to prevent spreading",
            "Use calamine lotion for itching",
            "Take antiviral medication if prescribed",
            "Keep nails trimmed to prevent scratching",
            "Avoid scratching to prevent scarring"
        ],
        "home_care": True,
        "emergency_signs": ["rash near eyes", "difficulty breathing", "confusion", "stiff neck", "bacterial infection of blisters"]
    },
    "Typhoid Fever": {
        "symptoms": ["sustained fever", "weakness", "stomach pain", "headache", "loss of appetite", "diarrhea", "constipation", "rash", "muscle aches", "sweating", "dry cough"],
        "severity": "High",
        "precautions": [
            "Seek medical attention for antibiotic treatment",
            "Drink only bottled or boiled water",
            "Eat only well-cooked food",
            "Wash hands frequently",
            "Complete full course of antibiotics"
        ],
        "home_care": False,
        "emergency_signs": ["intestinal perforation", "internal bleeding", "confusion", "very high fever unresponsive to treatment"]
    },
    "Arthritis": {
        "symptoms": ["joint pain", "joint swelling", "joint stiffness", "reduced range of motion", "warmth around joints", "redness around joints", "fatigue", "morning stiffness", "difficulty walking", "tender joints"],
        "severity": "Medium",
        "precautions": [
            "Take prescribed anti-inflammatory medications",
            "Apply hot and cold therapy",
            "Do gentle exercises and physiotherapy",
            "Maintain healthy weight",
            "Use assistive devices if needed"
        ],
        "home_care": True,
        "emergency_signs": ["sudden severe joint pain", "joint that is hot red and swollen", "fever with joint pain", "inability to move joint"]
    },
    "Jaundice": {
        "symptoms": ["yellow skin", "yellow eyes", "dark urine", "pale stools", "fatigue", "abdominal pain", "itching", "nausea", "vomiting", "fever", "weight loss"],
        "severity": "High",
        "precautions": [
            "Seek immediate medical evaluation",
            "Rest completely",
            "Stay hydrated",
            "Avoid alcohol completely",
            "Follow prescribed diet and medications"
        ],
        "home_care": False,
        "emergency_signs": ["very high bilirubin", "confusion", "bleeding tendency", "severe abdominal pain"]
    },
    "Heart Disease": {
        "symptoms": ["chest pain", "chest tightness", "shortness of breath", "fatigue", "irregular heartbeat", "pain radiating to arm", "pain radiating to jaw", "sweating", "nausea", "dizziness"],
        "severity": "High",
        "precautions": [
            "Call emergency services immediately if chest pain",
            "Take prescribed medications regularly",
            "Follow heart-healthy diet",
            "Exercise as recommended by doctor",
            "Quit smoking and avoid alcohol"
        ],
        "home_care": False,
        "emergency_signs": ["chest pain", "pain radiating to arm or jaw", "sudden shortness of breath", "sweating with chest discomfort", "fainting"]
    }
}

# Synonym mapping for NLP symptom extraction
SYMPTOM_SYNONYMS = {
    "runny nose": ["runny nose", "nasal discharge", "rhinorrhea", "dripping nose", "nose running", "mucus from nose"],
    "fever": ["fever", "high temperature", "pyrexia", "febrile", "hot body", "elevated temperature", "temperature"],
    "high fever": ["high fever", "very high temperature", "burning up", "high temperature", "104 degrees"],
    "cough": ["cough", "coughing", "dry cough", "mild cough"],
    "persistent cough": ["persistent cough", "cough for weeks", "chronic cough", "ongoing cough", "cough not going away"],
    "productive cough": ["productive cough", "cough with phlegm", "wet cough", "phlegm cough", "mucus cough"],
    "dry cough": ["dry cough", "non productive cough", "hacking cough"],
    "sore throat": ["sore throat", "throat pain", "painful swallowing", "throat hurts", "scratchy throat", "pharyngitis"],
    "headache": ["headache", "head pain", "head ache", "cephalgia", "head hurts", "pain in head"],
    "severe headache": ["severe headache", "extreme headache", "very bad headache", "splitting headache", "thunderclap headache"],
    "fatigue": ["fatigue", "tired", "tiredness", "exhaustion", "weakness", "lethargy", "no energy", "feeling weak"],
    "nausea": ["nausea", "nauseous", "feeling sick", "queasy", "sick to stomach", "want to vomit"],
    "vomiting": ["vomiting", "vomit", "throwing up", "puking", "emesis"],
    "diarrhea": ["diarrhea", "diarrhoea", "loose stools", "watery stools", "loose motions", "frequent stools"],
    "abdominal pain": ["abdominal pain", "stomach pain", "tummy ache", "belly pain", "stomach ache", "gut pain", "stomach cramps"],
    "chest pain": ["chest pain", "chest tightness", "chest discomfort", "chest pressure", "sternum pain"],
    "shortness of breath": ["shortness of breath", "difficulty breathing", "breathlessness", "dyspnea", "can not breathe", "trouble breathing", "labored breathing"],
    "joint pain": ["joint pain", "arthralgia", "joint ache", "pain in joints", "aching joints"],
    "muscle pain": ["muscle pain", "myalgia", "muscle ache", "muscle soreness", "body aches", "aching muscles"],
    "rash": ["rash", "skin rash", "skin eruption", "spots on skin", "skin spots"],
    "itching": ["itching", "pruritus", "itchy skin", "skin itch", "itchy"],
    "dizziness": ["dizziness", "dizzy", "vertigo", "lightheaded", "spinning sensation"],
    "blurred vision": ["blurred vision", "vision problems", "fuzzy vision", "poor vision", "vision blur"],
    "frequent urination": ["frequent urination", "polyuria", "urinating often", "peeing often", "increased urination"],
    "weight loss": ["weight loss", "losing weight", "unexplained weight loss", "dropping weight"],
    "sweating": ["sweating", "excessive sweating", "profuse sweating", "night sweats", "hyperhidrosis"],
    "chills": ["chills", "shivering", "rigor", "feeling cold", "goosebumps"],
    "loss of appetite": ["loss of appetite", "no appetite", "anorexia", "not hungry", "do not want to eat"],
    "sneezing": ["sneezing", "frequent sneezing", "sneezes"],
    "blood in cough": ["blood in cough", "coughing blood", "hemoptysis", "bloody sputum"],
    "wheezing": ["wheezing", "whistling breath", "noisy breathing", "breathing sound"],
    "pale skin": ["pale skin", "pallor", "paleness", "light skin", "whitish skin"],
    "yellow skin": ["yellow skin", "jaundice", "yellowing", "yellowish skin", "skin turned yellow"],
    "yellow eyes": ["yellow eyes", "yellowing of eyes", "scleral icterus", "white part of eyes yellow"],
    "dark urine": ["dark urine", "brown urine", "tea colored urine", "dark colored urine"],
    "nasal congestion": ["nasal congestion", "blocked nose", "stuffy nose", "congested nose", "stuffed up"],
    "loss of smell": ["loss of smell", "anosmia", "cannot smell", "no smell", "smell gone"],
    "loss of taste": ["loss of taste", "ageusia", "cannot taste", "no taste", "taste gone"],
    "body aches": ["body aches", "whole body pain", "generalized pain", "aching all over"],
    "tingling": ["tingling", "pins and needles", "numbness", "tingling sensation"],
    "cold hands": ["cold hands", "cold extremities", "cold feet", "cold limbs"],
    "dry skin": ["dry skin", "skin dryness", "flaky skin", "rough skin"],
    "hair loss": ["hair loss", "alopecia", "losing hair", "hair fall"],
    "constipation": ["constipation", "unable to pass stool", "hard stool", "no bowel movement"],
    "depression": ["depression", "feeling depressed", "sad", "low mood", "hopeless"],
    "confusion": ["confusion", "confused", "disoriented", "mental cloudiness", "cognitive impairment"],
    "burning urination": ["burning urination", "burning pee", "dysuria", "painful urination", "pain when urinating"],
    "skin blisters": ["blisters", "fluid filled blisters", "vesicles", "blistering"],
    "rapid heartbeat": ["rapid heartbeat", "palpitations", "fast heart rate", "tachycardia", "heart racing"],
    "pain radiating to arm": ["pain in arm", "arm pain radiating", "left arm pain", "pain shooting to arm"],
    "watery eyes": ["watery eyes", "teary eyes", "eye discharge", "excessive tearing"]
}

def generate_training_data():
    """Generate training examples from disease knowledge base."""
    print("Generating training data...")
    records = []
    
    for disease, info in DISEASE_DATA.items(): # type: ignore
        symptoms = info["symptoms"]# type: ignore
        
        # Generate multiple training samples per disease with variations
        for _ in range(150):  # 150 samples per disease
            # Randomly select 3-7 symptoms
            n_symptoms = np.random.randint(3, min(8, len(symptoms) + 1)) # type: ignore
            selected = np.random.choice(symptoms, size=n_symptoms, replace=False).tolist() # type: ignore
            
            # Add some noise symptoms occasionally
            all_symptoms = list(set([s for d in DISEASE_DATA.values() for s in d["symptoms"]])) # type: ignore
            if np.random.random() < 0.1:
                noise = np.random.choice(all_symptoms) # type: ignore
                selected.append(noise)
            
            symptom_text = " ".join(selected)
            records.append({"symptoms": symptom_text, "disease": disease}) # type: ignore
    
    df = pd.DataFrame(records) # type: ignore
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  Generated {len(df)} training samples for {len(DISEASE_DATA)} diseases") # type: ignore
    return df


def train_models(df): # type: ignore
    """Train multiple ML models and return best one."""
    print("\nTraining ML models...")
    
    X = df["symptoms"] # type: ignore
    y = df["disease"] # type: ignore
    
    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y) # type: ignore
    
    X_train, X_test, y_train, y_test = train_test_split( # type: ignore
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc # type: ignore
    )
    
    # Convert to lists for type compatibility
    X_train = X_train.tolist() # type: ignore
    X_test = X_test.tolist() # type: ignore
    
    # TF-IDF Vectorizer
    vectorizer = TfidfVectorizer( # type: ignore
        ngram_range=(1, 2),
        max_features=5000,
        min_df=2,
        sublinear_tf=True
    )
    
    models = {
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=5000, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, C=10, solver='lbfgs'))
        ]),
        "Linear SVM": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=5000, sublinear_tf=True)),
            ("clf", LinearSVC(max_iter=2000, C=1.0))
        ]),
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=5000, sublinear_tf=True, min_df=1)),
            ("clf", MultinomialNB(alpha=0.1))
        ])
    }
    
    best_model = None
    best_score = 0
    best_name = ""
    results = {}
    
    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)# type: ignore
        y_pred = model.predict(X_test)# type: ignore
        acc = accuracy_score(y_test, y_pred)# type: ignore
        elapsed = time.time() - t0
        results[name] = acc
        print(f"  {name}: {acc:.4f} accuracy ({elapsed:.1f}s)")
        
        if acc > best_score:
            best_score = acc
            best_model = model
            best_name = name
    
    print(f"\n  Best model: {best_name} ({best_score:.4f})")
    
    # Also get Logistic Regression for probability estimates
    lr_model = models["Logistic Regression"]
    
    return lr_model, best_model, le, results# type: ignore


def save_artifacts(lr_model, le):# type: ignore
    """Save model and supporting data."""
    os.makedirs("../backend/ml", exist_ok=True)
    
    # Save model
    with open("../backend/ml/model.pkl", "wb") as f:
        pickle.dump(lr_model, f)
    
    # Save label encoder
    with open("../backend/ml/label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    
    # Save disease knowledge base
    with open("../backend/ml/disease_data.json", "w") as f:
        json.dump(DISEASE_DATA, f, indent=2)
    
    # Save symptom synonyms
    with open("../backend/ml/symptom_synonyms.json", "w") as f:
        json.dump(SYMPTOM_SYNONYMS, f, indent=2)
    
    # Save all standard symptoms list
    all_symptoms = sorted(set([s for d in DISEASE_DATA.values() for s in d["symptoms"]]))# type: ignore
    with open("../backend/ml/symptoms_list.json", "w") as f:
        json.dump(all_symptoms, f, indent=2)
    
    print(f"\n  Saved model and artifacts to backend/ml/")
    print(f"  Diseases: {len(DISEASE_DATA)}")# type: ignore
    print(f"  Symptoms: {len(all_symptoms)}")# type: ignore
    print(f"  Synonyms: {len(SYMPTOM_SYNONYMS)}")


if __name__ == "__main__":
    print("=" * 60)
    print("  HealthAI - Disease Prediction Model Training")
    print("=" * 60)
    
    start = time.time()
    
    df = generate_training_data()
    lr_model, best_model, le, results = train_models(df)
    save_artifacts(lr_model, le)
    
    elapsed = time.time() - start
    print(f"\n  Total training time: {elapsed:.1f}s")
    print("\n  ✅ Training complete! Run the Flask backend to start the server.")
    print("=" * 60)
