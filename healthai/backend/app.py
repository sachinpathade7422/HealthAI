"""
HealthAI - Main Flask Application
Disease Prediction Web Application Backend

MEDICAL DISCLAIMER: This system is a decision-support tool and does NOT replace
professional medical diagnosis. Always consult a qualified healthcare professional.
"""

import os
from flask import Flask, jsonify, request

from healthai.backend.db.database import init_db, seed_demo_data
from healthai.backend.routes.auth import auth_bp
from healthai.backend.routes.prediction import prediction_bp
from healthai.backend.routes.doctor import doctor_bp


def create_app():
    app = Flask(__name__)
    app.config['SECRET_KEY'] = os.environ.get(
        'SECRET_KEY',
        'healthai-dev-secret-change-in-production'
    )
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

    # ─────────────────────────────────────────────
    # CORS (Development Mode - Allow All Origins)
    # ─────────────────────────────────────────────
    @app.after_request
    def add_cors_headers(response):
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Methods'] = 'GET, POST, PUT, DELETE, OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
        return response

    @app.before_request
    def handle_preflight():
        if request.method == 'OPTIONS':
            return app.make_default_options_response()

    # ─────────────────────────────────────────────
    # Register Blueprints
    # ─────────────────────────────────────────────
    app.register_blueprint(auth_bp, url_prefix='/api/auth')
    app.register_blueprint(prediction_bp, url_prefix='/api')
    app.register_blueprint(doctor_bp, url_prefix='/api/doctor')

    # ─────────────────────────────────────────────
    # Health Check
    # ─────────────────────────────────────────────
    @app.route('/api/health', methods=['GET'])
    def health_check():
        return jsonify({
            "status": "healthy",
            "service": "HealthAI Disease Prediction API",
            "version": "1.0.0",
            "disclaimer": "Decision-support tool only. Not a medical diagnosis."
        })

    # ─────────────────────────────────────────────
    # Error Handlers
    # ─────────────────────────────────────────────
    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Endpoint not found"}), 404

    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"error": "Internal server error"}), 500

    return app


# ─────────────────────────────────────────────
# Run Server
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print("  HealthAI - Disease Prediction Backend")
    print("=" * 60)

    print("\n  Initializing database...")
    init_db()
    seed_demo_data()

    print("\n  Demo Credentials:")
    print("  Patient:  patient@demo.com / patient123")
    print("  Doctor:   doctor@demo.com / doctor123")
    print("\n  API Base URL: http://localhost:5000/api")
    print("\n  ⚠  MEDICAL DISCLAIMER: This system is a decision-support")
    print("     tool and does NOT replace professional medical diagnosis.")
    print("=" * 60)

    app = create_app()
    app.run(debug=True, host='0.0.0.0', port=5000)