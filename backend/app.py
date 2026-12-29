import os
import base64
import secrets
from pathlib import Path
from functools import wraps

import cv2
import numpy as np
import torch

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    redirect,
    url_for,
    session
)

from ultralytics import YOLO


app = Flask(__name__)

# Configuration
app.secret_key = os.environ.get(
    "SECRET_KEY",
    "SafeVision-Development-Secret-Key"
)

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("RENDER") is not None,
    MAX_CONTENT_LENGTH=10 * 1024 * 1024
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"

# Login credentials
USERNAME = os.environ.get("APP_USERNAME", "admin")
PASSWORD = os.environ.get("APP_PASSWORD", "SafeVision@2026")

# Load trained model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

print("Loading SafeVision AI model...")

model = YOLO(str(MODEL_PATH))

DEVICE = "cpu"

print("Model loaded successfully!")
print("Classes:", model.names)


# Login protection
def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "username" not in session:
            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


# Login page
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
            and secrets.compare_digest(password, PASSWORD)
        ):

            session.clear()
            session["username"] = username

            return redirect(url_for("home"))

        error = "Invalid username or password."

    return render_template(
        "login.html",
        error=error
    )


# Home page
@app.route("/")
@login_required
def home():

    return render_template("index.html")


# Logout
@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# PPE Detection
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
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:

            return jsonify({
                "success": False,
                "error": "Invalid image."
            }), 400

        # Run trained model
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

                    "confidence": round(
                        confidence * 100,
                        2
                    ),

                    "box": coordinates

                })

        # Draw bounding boxes
        annotated_image = result.plot()

        success, buffer = cv2.imencode(
            ".jpg",
            annotated_image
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

    except Exception as error:

        print("Detection error:", str(error))

        return jsonify({

            "success": False,

            "error": "PPE detection failed. Check server logs."

        }), 500


# Health check
@app.route("/health")
def health():

    return jsonify({

        "success": True,

        "message": "SafeVision AI is running",

        "model": "YOLO26m",

        "device": DEVICE,

        "classes": model.names

    })


# Run application
if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=int(os.environ.get("PORT", 5000)),

        debug=False

    )