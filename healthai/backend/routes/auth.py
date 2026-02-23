from flask import Blueprint, request, jsonify
from healthai.backend.utils.auth import login_user, register_user, logout_user# type: ignore

auth_bp = Blueprint("auth", __name__)

@auth_bp.route("/login", methods=["POST"])
def login():
    data = request.get_json()
    result = login_user(data.get("email"), data.get("password"))# type: ignore
    
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result)


@auth_bp.route("/register", methods=["POST"])
def register():
    data = request.get_json()
    result = register_user(data)# type: ignore
    
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result)


@auth_bp.route("/logout", methods=["POST"])
def logout():
    token = request.headers.get("Authorization", "").replace("Bearer ", "")
    return jsonify(logout_user(token))