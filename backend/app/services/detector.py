
from pathlib import Path
from ultralytics import YOLO


# Locate our trained model
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "best.pt"


# Check whether the model exists
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"YOLO model not found: {MODEL_PATH}")


# Load the model once
model = YOLO(str(MODEL_PATH))


def detect_plates(image):
    """
    Detect license plates in an image.
    """

    results = model.predict(
        source=image,
        conf=0.25,
        verbose=False
    )

    detections = []

    for result in results:
        for box in result.boxes:

            coordinates = box.xyxy[0].tolist()
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])

            detections.append({
                "coordinates": coordinates,
                "confidence": confidence,
                "class_id": class_id,
                "class_name": result.names[class_id]
            })

    return detections
