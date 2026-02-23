"""
HealthAI - Doctor Panel API Routes
"""

import json# type: ignore
from flask import Blueprint, request, jsonify, g
from utils.auth import require_auth, require_role# type: ignore
from db.database import get_db

doctor_bp = Blueprint('doctor', __name__)


@doctor_bp.route('/patients', methods=['GET'])
@require_role('doctor')
def get_patients():
    """Get all patients with recent predictions."""
    conn = get_db()
    
    rows = conn.execute("""
        SELECT u.id, u.full_name, u.email, u.phone, u.gender, u.created_at,
               COUNT(p.id) as total_predictions,
               MAX(p.created_at) as last_prediction
        FROM users u
        LEFT JOIN predictions p ON u.id = p.patient_id
        WHERE u.role = 'patient'
        GROUP BY u.id
        ORDER BY last_prediction DESC NULLS LAST
    """).fetchall()
    
    conn.close()
    
    return jsonify({"patients": [dict(r) for r in rows]})


@doctor_bp.route('/pending-reviews', methods=['GET'])
@require_role('doctor')
def pending_reviews():
    """Get predictions pending doctor review."""
    conn = get_db()
    
    rows = conn.execute("""
        SELECT p.report_id, p.top_disease, p.top_confidence, p.severity,
               p.emergency_alert, p.created_at, p.doctor_status, p.raw_symptoms,
               u.full_name as patient_name, u.email as patient_email
        FROM predictions p
        JOIN users u ON p.patient_id = u.id
        WHERE p.doctor_status = 'pending'
        ORDER BY p.emergency_alert DESC, p.created_at DESC
    """).fetchall()
    
    conn.close()
    return jsonify({"reviews": [dict(r) for r in rows]})


@doctor_bp.route('/review/<report_id>', methods=['POST'])
@require_role('doctor')
def review_prediction(report_id):# type: ignore
    """Doctor adds notes and confirms/rejects prediction."""
    data = request.get_json()
    
    status = data.get('status')  # 'confirmed' or 'rejected'
    notes = data.get('notes', '')
    
    if status not in ['confirmed', 'rejected']:
        return jsonify({"error": "Status must be 'confirmed' or 'rejected'"}), 400
    
    conn = get_db()
    
    pred = conn.execute("SELECT * FROM predictions WHERE report_id = ?", (report_id,)).fetchone()# type: ignore
    if not pred:
        conn.close()
        return jsonify({"error": "Report not found"}), 404
    
    conn.execute("""
        UPDATE predictions
        SET doctor_id = ?, doctor_notes = ?, doctor_status = ?
        WHERE report_id = ?
    """, (g.current_user['id'], notes, status, report_id))# type: ignore
    conn.commit()
    conn.close()
    
    return jsonify({
        "message": f"Prediction {status} successfully",
        "report_id": report_id,
        "status": status
    })


@doctor_bp.route('/patient/<int:patient_id>/history', methods=['GET'])
@require_role('doctor')
def patient_history(patient_id):# type: ignore
    """Get prediction history for a specific patient."""
    conn = get_db()
    
    patient = conn.execute(
        "SELECT id, full_name, email, phone, gender, date_of_birth FROM users WHERE id = ? AND role = 'patient'",
        (patient_id,)# type: ignore
    ).fetchone()
    
    if not patient:
        conn.close()
        return jsonify({"error": "Patient not found"}), 404
    
    predictions = conn.execute("""
        SELECT report_id, top_disease, top_confidence, severity,
               emergency_alert, created_at, doctor_status, doctor_notes
        FROM predictions
        WHERE patient_id = ?
        ORDER BY created_at DESC
    """, (patient_id,)).fetchall()# type: ignore
    
    conn.close()
    
    return jsonify({
        "patient": dict(patient),
        "predictions": [dict(p) for p in predictions]
    })


@doctor_bp.route('/stats', methods=['GET'])
@require_role('doctor')
def doctor_stats():
    """Dashboard statistics."""
    conn = get_db()
    
    stats = {}
    stats['total_patients'] = conn.execute(
        "SELECT COUNT(*) FROM users WHERE role = 'patient'"
    ).fetchone()[0]
    
    stats['total_predictions'] = conn.execute(
        "SELECT COUNT(*) FROM predictions"
    ).fetchone()[0]
    
    stats['pending_reviews'] = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE doctor_status = 'pending'"
    ).fetchone()[0]
    
    stats['emergency_cases'] = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE emergency_alert = 1 AND doctor_status = 'pending'"
    ).fetchone()[0]
    
    # Top diseases
    top_diseases = conn.execute("""
        SELECT top_disease, COUNT(*) as count
        FROM predictions
        GROUP BY top_disease
        ORDER BY count DESC
        LIMIT 5
    """).fetchall()
    
    stats['top_diseases'] = [dict(d) for d in top_diseases]
    
    # Recent predictions
    recent = conn.execute("""
        SELECT p.report_id, p.top_disease, p.severity, p.created_at, p.emergency_alert,
               u.full_name as patient_name
        FROM predictions p
        JOIN users u ON p.patient_id = u.id
        ORDER BY p.created_at DESC
        LIMIT 5
    """).fetchall()
    
    stats['recent_predictions'] = [dict(r) for r in recent]
    
    conn.close()
    return jsonify(stats)
