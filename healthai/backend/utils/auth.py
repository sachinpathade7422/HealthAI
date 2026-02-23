"""
HealthAI - Authentication Utilities
Token-based session management with secure password hashing.
"""

import secrets
import os
import sys
from datetime import datetime, timedelta
from functools import wraps
from flask import request, jsonify, g

from flask import Blueprint, request, jsonify

auth_bp = Blueprint('auth', __name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from db.database import get_db, verify_password, hash_password


TOKEN_EXPIRY_HOURS = 24


def create_session(user_id: int) -> str:
    """Create a new session token for user."""
    token = secrets.token_hex(32)
    expires_at = (datetime.now() + timedelta(hours=TOKEN_EXPIRY_HOURS)).isoformat()
    
    conn = get_db()
    conn.execute(
        "INSERT INTO sessions (user_id, token, expires_at) VALUES (?, ?, ?)",
        (user_id, token, expires_at)
    )
    conn.execute(
        "UPDATE users SET last_login = ? WHERE id = ?",
        (datetime.now().isoformat(), user_id)
    )
    conn.commit()
    conn.close()
    return token


def validate_token(token: str) -> dict | None:# type: ignore
    """Validate session token and return user info."""
    if not token:
        return None
    
    conn = get_db()
    result = conn.execute("""
        SELECT s.user_id, s.expires_at, u.email, u.role, u.full_name, u.id
        FROM sessions s
        JOIN users u ON s.user_id = u.id
        WHERE s.token = ? AND u.is_active = 1
    """, (token,)).fetchone()
    conn.close()
    
    if not result:
        return None
    
    # Check expiry
    try:
        expires = datetime.fromisoformat(result['expires_at'])
        if datetime.now() > expires:
            return None
    except:
        return None
    
    return dict(result)


def require_auth(f):# type: ignore
    """Decorator to require authentication."""
    @wraps(f)# type: ignore
    def decorated(*args, **kwargs):# type: ignore
        auth_header = request.headers.get('Authorization', '')
        token = auth_header.replace('Bearer ', '').strip()
        
        user = validate_token(token)# type: ignore
        if not user:
            return jsonify({"error": "Unauthorized. Please login."}), 401
        
        g.current_user = user
        return f(*args, **kwargs)# type: ignore
    return decorated# type: ignore


def require_role(role: str):# type: ignore
    """Decorator to require specific role."""
    def decorator(f):# type: ignore
        @wraps(f)# type: ignore
        @require_auth
        def decorated(*args, **kwargs):# type: ignore
            if g.current_user['role'] != role:
                return jsonify({"error": f"Access denied. {role.title()} role required."}), 403
            return f(*args, **kwargs)# type: ignore
        return decorated# type: ignore
    return decorator# type: ignore


def login_user(email: str, password: str) -> dict:# type: ignore
    """Attempt login. Returns user info + token or error."""
    if not email or not password:
        return {"error": "Email and password required"}# type: ignore
    
    conn = get_db()
    user = conn.execute(
        "SELECT * FROM users WHERE email = ? AND is_active = 1",
        (email.lower().strip(),)
    ).fetchone()
    conn.close()
    
    if not user:
        return {"error": "Invalid email or password"}# type: ignore
    
    if not verify_password(password, user['password_hash'], user['salt']):
        return {"error": "Invalid email or password"}# type: ignore
    
    token = create_session(user['id'])
    
    return {
        "token": token,# type: ignore
        "user": {
            "id": user['id'],
            "email": user['email'],
            "full_name": user['full_name'],
            "role": user['role'],
            "phone": user['phone'],
            "gender": user['gender'],
            "date_of_birth": user['date_of_birth'],
            "specialization": user['specialization'],
            "license_number": user['license_number'],
        }
    }


def register_user(data: dict) -> dict:# type: ignore
    """Register new user. Returns user info + token or error."""
    required = ['email', 'password', 'full_name', 'role']
    for field in required:
        if not data.get(field):# type: ignore
            return {"error": f"'{field}' is required"}# type: ignore
    
    if data['role'] not in ['patient', 'doctor']:
        return {"error": "Role must be 'patient' or 'doctor'"}# type: ignore
    
    if len(data['password']) < 6:# type: ignore
        return {"error": "Password must be at least 6 characters"}# type: ignore
    
    conn = get_db()
    
    # Check email uniqueness
    existing = conn.execute(
        "SELECT id FROM users WHERE email = ?",
        (data['email'].lower().strip(),)# type: ignore
    ).fetchone()
    
    if existing:
        conn.close()
        return {"error": "Email already registered"}# type: ignore
    
    pw_hash, salt = hash_password(data['password'])# type: ignore
    
    try:
        cursor = conn.execute("""
            INSERT INTO users (email, password_hash, salt, role, full_name, phone,
                               date_of_birth, gender, license_number, specialization)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (# type: ignore
            data['email'].lower().strip(),# type: ignore
            pw_hash, salt,
            data['role'],
            data['full_name'],
            data.get('phone', ''),# type: ignore
            data.get('date_of_birth', ''),# type: ignore
            data.get('gender', ''),# type: ignore
            data.get('license_number', ''),# type: ignore
            data.get('specialization', ''),# type: ignore
        ))
        user_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        token = create_session(user_id)# type: ignore
        
        return {
            "token": token,# type: ignore
            "user": {
                "id": user_id,
                "email": data['email'],
                "full_name": data['full_name'],
                "role": data['role'],
            }
        }
    except Exception as e:
        conn.close()
        return {"error": str(e)}# type: ignore


def logout_user(token: str) -> dict:# type: ignore
    """Invalidate session token."""
    conn = get_db()
    conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
    conn.commit()
    conn.close()
    return {"message": "Logged out successfully"}# type: ignore


@auth_bp.route('/login', methods=['POST'])
def login():
    data = request.get_json()
    result = login_user(data.get('email'), data.get('password'))# type: ignore
    
    if 'error' in result:
        return jsonify(result), 400
    return jsonify(result)


@auth_bp.route('/register', methods=['POST'])
def register():
    data = request.get_json()
    result = register_user(data)# type: ignore
    
    if 'error' in result:
        return jsonify(result), 400
    return jsonify(result)


@auth_bp.route('/logout', methods=['POST'])
@require_auth
def logout():
    token = request.headers.get('Authorization', '').replace('Bearer ', '')
    result = logout_user(token)# type: ignore
    return jsonify(result)  