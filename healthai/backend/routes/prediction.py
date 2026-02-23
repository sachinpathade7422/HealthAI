"""
HealthAI - Prediction API Routes
"""

import json
import uuid
import os
from datetime import datetime
from flask import Blueprint, request, jsonify, send_file, g

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from utils.auth import require_auth# type: ignore
from utils.symptom_extractor import extract_symptoms, search_symptoms, get_all_symptoms# type: ignore
from utils.predictor import predict_diseases# type: ignore
from utils.pdf_generator import generate_report# type: ignore
from utils.email_sender import send_report_email# type: ignore
from db.database import get_db

prediction_bp = Blueprint('prediction', __name__)


@prediction_bp.route('/symptoms/search', methods=['GET'])
def search_symptoms_api():
    """Search symptoms for autocomplete."""
    query = request.args.get('q', '')
    limit = int(request.args.get('limit', 10))
    results = search_symptoms(query, limit)# type: ignore
    return jsonify({"symptoms": results})


@prediction_bp.route('/symptoms/all', methods=['GET'])
def all_symptoms():
    """Get all available symptoms."""
    symptoms = get_all_symptoms()# type: ignore
    return jsonify({"symptoms": symptoms, "count": len(symptoms)})# type: ignore


@prediction_bp.route('/predict', methods=['POST'])
@require_auth
def predict():
    """
    Main prediction endpoint.
    Accepts raw symptom text or list of symptoms.
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400
    
    raw_text = data.get('raw_symptoms', '')
    symptom_list = data.get('symptoms', [])
    
    if not raw_text and not symptom_list:
        return jsonify({"error": "Provide 'raw_symptoms' text or 'symptoms' list"}), 400
    
    # Extract symptoms from text if provided
    extraction_result = None
    final_symptoms = symptom_list
    
    if raw_text:
        extraction_result = extract_symptoms(raw_text)# type: ignore
        if not symptom_list:
            final_symptoms = extraction_result['matched_symptoms']# type: ignore
    
    if not final_symptoms:
        return jsonify({
            "error": "No recognizable symptoms found. Please describe your symptoms in more detail.",
            "extraction": extraction_result
        }), 422
    
    # Run prediction
    result = predict_diseases(final_symptoms)# type: ignore
    
    if "error" in result and not result.get("predictions"):# type: ignore
        return jsonify(result), 422
    
    # Generate report ID
    report_id = f"HA-{datetime.now().strftime('%Y%m%d')}-{str(uuid.uuid4())[:8].upper()}"
    
    # Save to database
    patient_id = g.current_user['id']
    
    conn = get_db()
    
    try:
        conn.execute("""
            INSERT INTO predictions (
                patient_id, report_id, raw_symptoms, extracted_symptoms,
                top_disease, top_confidence, all_predictions,
                severity, emergency_alert, precautions, doctor_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
        """, (
            patient_id,# type: ignore
            report_id,
            raw_text or ', '.join(symptom_list),
            json.dumps(final_symptoms),
            result.get('top_disease', 'Unknown'),# type: ignore
            result.get('top_confidence', 0),# type: ignore
            json.dumps(result.get('predictions', [])),# type: ignore
            result.get('severity', 'Medium'),# type: ignore
            1 if result.get('emergency_alert') else 0,# type: ignore
            json.dumps(result.get('predictions', [{}])[0].get('precautions', []) if result.get('predictions') else [])# type: ignore
        ))
        conn.commit()
    except Exception as e:
        conn.close()
        return jsonify({"error": f"Database error: {str(e)}"}), 500
    
    conn.close()
    
    return jsonify({
        "success": True,
        "report_id": report_id,
        "extraction": extraction_result,
        "prediction": result
    })


@prediction_bp.route('/report/<report_id>/pdf', methods=['GET'])
@require_auth
def download_pdf(report_id):# type: ignore
    """Generate and download PDF report."""
    conn = get_db()
    
    pred = conn.execute("""
        SELECT p.*, u.full_name, u.email, u.phone, u.gender, u.date_of_birth, u.id as uid
        FROM predictions p
        JOIN users u ON p.patient_id = u.id
        WHERE p.report_id = ?
    """, (report_id,)).fetchone()# type: ignore
    
    if not pred:
        conn.close()
        return jsonify({"error": "Report not found"}), 404
    
    # Access control: patient owns it OR doctor
    user = g.current_user
    if user['role'] == 'patient' and pred['patient_id'] != user['id']:
        conn.close()
        return jsonify({"error": "Access denied"}), 403
    
    conn.close()
    
    patient_info = {# type: ignore
        'id': pred['uid'],
        'full_name': pred['full_name'],
        'email': pred['email'],
        'phone': pred['phone'] or 'N/A',
        'gender': pred['gender'] or 'N/A',
        'date_of_birth': pred['date_of_birth'] or 'N/A',
    }
    
    predictions = json.loads(pred['all_predictions'])
    extracted_symptoms = json.loads(pred['extracted_symptoms'])
    precautions = json.loads(pred['precautions']) if pred['precautions'] else []# type: ignore
    
    prediction_result = {# type: ignore
        'raw_symptoms': pred['raw_symptoms'],
        'extracted_symptoms': extracted_symptoms,
        'predictions': predictions,
        'top_disease': pred['top_disease'],
        'top_confidence': pred['top_confidence'],
        'severity': pred['severity'],
        'emergency_alert': bool(pred['emergency_alert']),
        'emergency_symptoms': [],
        'explanation': {
            'confidence_text': f"Confidence: {pred['top_confidence']}%",
            'reasoning': f"Based on {len(extracted_symptoms)} symptoms analyzed.",
            'key_symptoms': extracted_symptoms[:5],
        },
        'doctor_notes': pred['doctor_notes'],
    }
    
    pdf_path = generate_report(patient_info, prediction_result, report_id)# type: ignore
    
    # Update PDF path in DB
    conn2 = get_db()
    conn2.execute("UPDATE predictions SET pdf_path = ? WHERE report_id = ?",
                  (pdf_path, report_id))# type: ignore
    conn2.commit()
    conn2.close()
    
    return send_file(
        pdf_path,
        mimetype='application/pdf',
        as_attachment=True,
        download_name=f"HealthAI_Report_{report_id}.pdf"
    )


@prediction_bp.route('/report/<report_id>/email', methods=['POST'])
@require_auth
def email_report(report_id):# type: ignore
    """Email PDF report to patient."""
    conn = get_db()
    pred = conn.execute("""
        SELECT p.*, u.full_name, u.email, u.phone, u.gender, u.date_of_birth, u.id as uid
        FROM predictions p
        JOIN users u ON p.patient_id = u.id
        WHERE p.report_id = ?
    """, (report_id,)).fetchone()# type: ignore
    conn.close()
    
    if not pred:
        return jsonify({"error": "Report not found"}), 404
    
    user = g.current_user
    if user['role'] == 'patient' and pred['patient_id'] != user['id']:
        return jsonify({"error": "Access denied"}), 403
    
    # Generate PDF first
    patient_info = {# type: ignore
        'id': pred['uid'],
        'full_name': pred['full_name'],
        'email': pred['email'],
        'phone': pred['phone'] or 'N/A',
        'gender': pred['gender'] or 'N/A',
        'date_of_birth': pred['date_of_birth'] or 'N/A',
    }
    
    predictions = json.loads(pred['all_predictions'])
    extracted_symptoms = json.loads(pred['extracted_symptoms'])
    
    prediction_result = {# type: ignore
        'raw_symptoms': pred['raw_symptoms'],
        'extracted_symptoms': extracted_symptoms,
        'predictions': predictions,
        'top_disease': pred['top_disease'],
        'top_confidence': pred['top_confidence'],
        'severity': pred['severity'],
        'emergency_alert': bool(pred['emergency_alert']),
        'emergency_symptoms': [],
        'explanation': {
            'confidence_text': f"Confidence: {pred['top_confidence']}%",
            'reasoning': f"Based on {len(extracted_symptoms)} symptoms analyzed.",
            'key_symptoms': extracted_symptoms[:5],
        },
        'doctor_notes': pred['doctor_notes'],
    }
    
    pdf_path = generate_report(patient_info, prediction_result, report_id)# type: ignore
    
    result = send_report_email(# type: ignore
        to_email=pred['email'],
        patient_name=pred['full_name'],
        report_id=report_id,# type: ignore
        top_disease=pred['top_disease'],
        severity=pred['severity'],
        pdf_path=pdf_path
    )
    
    if result['success']:
        conn3 = get_db()
        conn3.execute("UPDATE predictions SET email_sent = 1 WHERE report_id = ?", (report_id,))# type: ignore
        conn3.commit()
        conn3.close()
    
    return jsonify(result)


@prediction_bp.route('/history', methods=['GET'])
@require_auth
def patient_history():
    """Get prediction history for current patient."""
    user = g.current_user
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 10))
    offset = (page - 1) * per_page
    
    conn = get_db()
    
    if user['role'] == 'patient':
        where = "WHERE p.patient_id = ?"
        params = (user['id'],)
    else:
        where = ""
        params = ()
    
    total = conn.execute(f"SELECT COUNT(*) FROM predictions p {where}", params).fetchone()[0]
    
    rows = conn.execute(f"""
        SELECT p.report_id, p.top_disease, p.top_confidence, p.severity,
               p.emergency_alert, p.created_at, p.doctor_status, p.email_sent,
               u.full_name as patient_name
        FROM predictions p
        JOIN users u ON p.patient_id = u.id
        {where}
        ORDER BY p.created_at DESC
        LIMIT ? OFFSET ?
    """, (*params, per_page, offset)).fetchall()
    
    conn.close()
    
    history = [dict(r) for r in rows]
    
    return jsonify({
        "history": history,
        "total": total,
        "page": page,
        "per_page": per_page,
        "pages": (total + per_page - 1) // per_page
    })


@prediction_bp.route('/report/<report_id>', methods=['GET'])
@require_auth
def get_report(report_id):# type: ignore
    """Get full report details."""
    conn = get_db()
    pred = conn.execute("""
        SELECT p.*, u.full_name, u.email, u.phone, u.gender, u.date_of_birth
        FROM predictions p
        JOIN users u ON p.patient_id = u.id
        WHERE p.report_id = ?
    """, (report_id,)).fetchone()# type: ignore
    conn.close()
    
    if not pred:
        return jsonify({"error": "Report not found"}), 404
    
    user = g.current_user
    if user['role'] == 'patient' and pred['patient_id'] != user['id']:
        return jsonify({"error": "Access denied"}), 403
    
    result = dict(pred)
    result['all_predictions'] = json.loads(result['all_predictions'])
    result['extracted_symptoms'] = json.loads(result['extracted_symptoms'])
    result['precautions'] = json.loads(result['precautions']) if result['precautions'] else []
    
    return jsonify(result)
