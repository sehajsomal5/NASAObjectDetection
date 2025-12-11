# from ultralytics import YOLO
# from pathlib import Path
# import uuid
# import cv2

# # Load your YOLOv8 model
# MODEL_PATH = "best.pt"  # Make sure this file exists in the backend directory
# model = YOLO(MODEL_PATH)

# def predict(image_path: str, save_dir="static/annotated_images"):
#     """
#     Predict objects in an image and save annotated image.
#     Returns a dictionary with predictions and annotated image path.
#     """
#     save_dir_path = Path(save_dir)
#     save_dir_path.mkdir(parents=True, exist_ok=True)

#     try:
#         # Run inference
#         results = model(image_path)

#         predictions = []
#         for r in results:
#             boxes = r.boxes.xyxy.cpu().numpy()  # bounding boxes
#             confidences = r.boxes.conf.cpu().numpy()  # confidences
#             class_ids = r.boxes.cls.cpu().numpy()  # class indices
#             names = r.names  # class names

#             for i, box in enumerate(boxes):
#                 predictions.append({
#                     "name": names[int(class_ids[i])],
#                     "confidence": float(confidences[i]),
#                     "box": [float(coord) for coord in box]
#                 })

#         # Generate unique filename for annotated image
#         annotated_filename = f"annotated_{uuid.uuid4().hex}.png"
#         annotated_path = save_dir_path / annotated_filename

#         # Get annotated image from results and save using OpenCV
#         annotated_img = results[0].plot()  # returns ndarray
#         cv2.imwrite(str(annotated_path), cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))

#         return {
#             "predictions": predictions,
#             "annotated_path": str(annotated_path).replace("\\", "/")
#         }

#     except Exception as e:
#         print("Error during prediction:", e)
#         return {"error": str(e)}

from ultralytics import YOLO
from pathlib import Path
import uuid
import cv2
import pyttsx3
import numpy as np

# Load your YOLOv8 model
MODEL_PATH = "best.pt"  # Make sure this file exists in the backend directory
model = YOLO(MODEL_PATH)

# Initialize TTS engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)
engine.setProperty('volume', 1.0)

def get_position(box, frame_shape):
    """
    Calculate object position: top-left, top-center, center-right, etc.
    """
    x1, y1, x2, y2 = box
    frame_height, frame_width = frame_shape[:2]
    box_center_x = (x1 + x2) / 2
    box_center_y = (y1 + y2) / 2

    # Horizontal
    if box_center_x < frame_width / 3:
        horizontal = "left"
    elif box_center_x < 2 * frame_width / 3:
        horizontal = "center"
    else:
        horizontal = "right"

    # Vertical
    if box_center_y < frame_height / 3:
        vertical = "top"
    elif box_center_y < 2 * frame_height / 3:
        vertical = "middle"
    else:
        vertical = "bottom"

    return f"{vertical}-{horizontal}"

def predict(image_path: str, save_dir="static/annotated_images"):
    """
    Predict objects in an image and save annotated image.
    Returns a dictionary with predictions and annotated image path.
    """
    save_dir_path = Path(save_dir)
    save_dir_path.mkdir(parents=True, exist_ok=True)

    try:
        # Run inference
        results = model(image_path)

        predictions = []
        annotated_img = None

        for r in results:
            boxes = r.boxes.xyxy.cpu().numpy()  # bounding boxes
            confidences = r.boxes.conf.cpu().numpy()  # confidences
            class_ids = r.boxes.cls.cpu().numpy()  # class indices
            names = r.names  # class names

            # Load image once for position calculation
            if annotated_img is None:
                annotated_img = r.orig_img.copy()

            for i, box in enumerate(boxes):
                obj_name = names[int(class_ids[i])]
                position = get_position(box, annotated_img.shape)

                # Speak the object and position
                engine.say(f"{obj_name} at {position}")
                engine.runAndWait()

                predictions.append({
                    "name": obj_name,
                    "confidence": float(confidences[i]),
                    "box": [float(coord) for coord in box],
                    "position": position
                })

        # Generate unique filename for annotated image
        annotated_filename = f"annotated_{uuid.uuid4().hex}.png"
        annotated_path = save_dir_path / annotated_filename

        # Get annotated image from results and save using OpenCV
        annotated_img = results[0].plot()  # returns ndarray
        cv2.imwrite(str(annotated_path), cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))

        return {
            "predictions": predictions,
            "annotated_path": str(annotated_path).replace("\\", "/")
        }

    except Exception as e:
        print("Error during prediction:", e)
        return {"error": str(e)}
