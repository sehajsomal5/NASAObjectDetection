from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from model import predict
from pathlib import Path
import os

app = Flask(__name__)
CORS(app)

# Folders
UPLOAD_FOLDER = Path("uploads")
ANNOTATED_FOLDER = Path("static/annotated_images")
UPLOAD_FOLDER.mkdir(exist_ok=True)
ANNOTATED_FOLDER.mkdir(parents=True, exist_ok=True)

# ------------------------
# ROUTE: File Upload + Predict
# ------------------------
@app.route("/predict", methods=["POST"])
def handle_predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    uploaded_path = UPLOAD_FOLDER / file.filename
    file.save(uploaded_path)

    try:
        result = predict(str(uploaded_path), str(ANNOTATED_FOLDER))
        return jsonify(result)
    except Exception as e:
        print("Error during prediction:", e)
        return jsonify({"error": str(e)}), 500

# ------------------------
# ROUTE: Serve Annotated Images
# ------------------------
@app.route("/annotated/<filename>")
def get_annotated(filename):
    return send_from_directory(ANNOTATED_FOLDER, filename)

# ------------------------
# ROUTE: Test or Home
# ------------------------
@app.route("/")
def index():
    return jsonify({"message": "Safety Detection API is running"})

# ------------------------
# ROUTE: Example for live stream if needed
# ------------------------
@app.route("/predict-stream", methods=["POST"])
def handle_stream():
    """
    Optional: handle frames sent from camera stream.
    Frontend can send base64 or files.
    """
    if 'frame' not in request.files:
        return jsonify({"error": "No frame sent"}), 400
    
    frame_file = request.files['frame']
    filename = f"frame_{frame_file.filename}"
    uploaded_path = UPLOAD_FOLDER / filename
    frame_file.save(uploaded_path)

    try:
        result = predict(str(uploaded_path), str(ANNOTATED_FOLDER))
        return jsonify(result)
    except Exception as e:
        print("Error during stream prediction:", e)
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
