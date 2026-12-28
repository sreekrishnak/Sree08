from flask import (
    Flask, render_template, request,
    jsonify, redirect, url_for, session
)

from flask_cors import CORS
from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from ultralytics import YOLO
from pathlib import Path
from functools import wraps
from getpass import getpass

import secrets
import cv2
import numpy as np
import base64
import torch


app = Flask(__name__)

# Stable secret key for local development.
# Keep this value private.
app.secret_key = "SafeVision-CNN-2026-Private-Session-Key"

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    MAX_CONTENT_LENGTH=10 * 1024 * 1024
)

CORS(app)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "runs" / "detect" / "runs" /
    "PPE" / "YOLO26m_GPU" / "weights" / "best.pt"
)

# LOGIN CREDENTIALS

USERNAME = input("Create your login username: ").strip()
PASSWORD = getpass("Create your login password: ")

if not USERNAME or not PASSWORD:
    raise ValueError("Username and password cannot be empty.")

PASSWORD_HASH = generate_password_hash(PASSWORD)

# LOAD TRAINED MODEL

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

print("\nLoading CNN PPE model...")

model = YOLO(str(MODEL_PATH))

DEVICE = 0 if torch.cuda.is_available() else "cpu"

print("Model loaded successfully!")
print("Device:", DEVICE)


# PREVENT BROWSER CACHING OF PRIVATE PAGES

@app.after_request
def add_security_headers(response):

    response.headers["Cache-Control"] = (
        "no-store, no-cache, must-revalidate, private"
    )

    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    return response


# LOGIN PROTECTION

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "username" not in session:

            if request.path == "/detect":
                return jsonify({
                    "success": False,
                    "error": "Please login first."
                }), 401

            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


# HOME PAGE

@app.route("/")
def home():

    if "username" not in session:
        return redirect(url_for("login"))

    return render_template("index.html")


# LOGIN PAGE

@app.route("/login", methods=["GET", "POST"])
def login():

    if "username" in session:
        return redirect(url_for("home"))

    error = None

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if (
            secrets.compare_digest(username, USERNAME)
            and check_password_hash(PASSWORD_HASH, password)
        ):

            session.clear()
            session["username"] = username

            return redirect(url_for("home"))

        error = "Invalid username or password."

    return render_template("login.html", error=error)


# LOGOUT

@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# PPE DETECTION

@app.route("/detect", methods=["POST"])
@login_required
def detect():

    try:

        if "image" not in request.files:
            return jsonify({
                "success": False,
                "error": "Please upload an image."
            }), 400

        file = request.files["image"]

        image_bytes = file.read()

        image_array = np.frombuffer(
            image_bytes, np.uint8
        )

        image = cv2.imdecode(
            image_array, cv2.IMREAD_COLOR
        )

        if image is None:
            return jsonify({
                "success": False,
                "error": "Invalid image."
            }), 400

        results = model.predict(
            source=image,
            conf=0.25,
            imgsz=640,
            device=DEVICE,
            verbose=False
        )

        result = results[0]

        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                coordinates = list(
                    map(int, box.xyxy[0].tolist())
                )

                detections.append({
                    "class": model.names[class_id],
                    "confidence": round(confidence * 100, 2),
                    "box": coordinates
                })

        annotated_image = result.plot()

        success, buffer = cv2.imencode(
            ".jpg", annotated_image
        )

        if not success:
            raise ValueError("Image encoding failed.")

        image_base64 = base64.b64encode(
            buffer
        ).decode("utf-8")

        return jsonify({
            "success": True,
            "image": image_base64,
            "detections": detections,
            "total_detections": len(detections)
        })

    except Exception as e:

        print("Detection error:", str(e))

        return jsonify({
            "success": False,
            "error": "PPE detection failed. Check the server terminal."
        }), 500


# HEALTH CHECK

@app.route("/health")
@login_required
def health():

    return jsonify({
        "success": True,
        "message": "CNN PPE Detection is running",
        "classes": model.names
    })


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
