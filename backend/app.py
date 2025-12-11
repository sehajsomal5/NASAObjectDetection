from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import os
import shutil

# ------------------------------
# Setup
# ------------------------------
app = FastAPI(title="Safety Object Detection API")

# Load YOLOv8 model once
model_path = "model/best.pt"
model = YOLO(model_path)

# Create folders if they don't exist
UPLOAD_FOLDER = "uploads"
PREDICTION_FOLDER = "predictions"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PREDICTION_FOLDER, exist_ok=True)

# ------------------------------
# API Endpoints
# ------------------------------

@app.get("/")
def root():
    return {"message": "Safety Object Detection API is running."}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Save uploaded image
        upload_path = os.path.join(UPLOAD_FOLDER, file.filename)
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Run prediction
        results = model.predict(upload_path)

        # Prepare JSON response and optionally save annotated images
        predictions = []
        for i, result in enumerate(results):
            # Save annotated image
            save_path = os.path.join(PREDICTION_FOLDER, f"pred_{file.filename}")
            result.plot(save=True, filename=save_path)

            # Extract detection info
            for box, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
                predictions.append({
                    "class_id": int(cls),
                    "confidence": float(conf),
                    "bbox": [float(x) for x in box]
                })

        return JSONResponse(content={
            "predictions": predictions,
            "annotated_image": save_path
        })

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
