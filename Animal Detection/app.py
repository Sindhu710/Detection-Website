import atexit
import base64
import os
import tempfile
import uuid
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from ultralytics import YOLO
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = Path(tempfile.mkdtemp(prefix="animal-detection-"))
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

ANIMAL_CLASSES = {
    "alligator", "antelope", "bear", "bee", "bird", "bison", "boar", "buffalo", "butterfly",
    "camel", "cat", "caterpillar", "cheetah", "chicken", "chimpanzee", "cow",
    "coyote", "crab", "crocodile", "deer", "dog", "dolphin", "donkey", "duck",
    "eagle", "elephant", "elk", "fox", "frog", "giraffe", "goat", "goose", "hawk",
    "gorilla", "hamster", "hare", "hedgehog", "hippopotamus", "horse", "hyena",
    "jaguar", "kangaroo", "koala", "leopard", "lion", "lizard", "llama", "monkey",
    "moose", "mouse", "octopus", "ostrich", "otter", "owl", "panda", "parrot",
    "penguin", "pig", "polar bear", "porcupine", "rabbit", "raccoon", "rat",
    "rhinoceros", "scorpion", "seal", "shark", "sheep", "snake", "spider",
    "squirrel", "tiger", "turtle", "whale", "wolf", "zebra",
}
CARNIVORE_CLASSES = {
    "alligator", "bear", "cat", "cheetah", "coyote", "crocodile", "dog", "eagle",
    "fox", "hawk", "hyena", "jaguar", "leopard", "lion", "otter", "owl",
    "polar bear", "seal", "shark", "snake", "tiger", "wolf",
}

app = Flask(__name__, template_folder=str(BASE_DIR))
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

_model = None
_video_results = {}


def load_model():
    global _model
    if _model is None:
        configured_path = os.environ.get("ANIMAL_MODEL")
        sibling_weights = BASE_DIR.parent / "Car Detection" / "yolov8n.pt"
        if configured_path:
            configured_file = Path(configured_path)
            model_path = str(
                configured_file if configured_file.is_absolute()
                else BASE_DIR / configured_file
            )
        else:
            model_path = (
                str(sibling_weights) if sibling_weights.is_file() else "yolov8n.pt"
            )
        _model = YOLO(model_path)
    return _model


def _classify_frame(frame):
    results = load_model().predict(source=frame, conf=0.25, verbose=False)
    detections = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            label = str(result.names[class_id]).strip().lower().replace("_", " ")
            if label not in ANIMAL_CLASSES:
                continue

            carnivore = label in CARNIVORE_CLASSES
            x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].cpu().tolist())
            color = (0, 0, 255) if carnivore else (40, 210, 100)
            confidence = float(box.conf[0].item())
            display_label = f"{label.title()} {confidence:.0%}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text_y = max(y1 - 8, 20)
            cv2.putText(
                frame,
                display_label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )
            detections.append({
                "class": label.title(),
                "confidence": round(confidence, 4),
                "carnivore": carnivore,
            })

    return detections


def _image_response(file_storage):
    encoded = np.frombuffer(file_storage.read(), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify(error="The uploaded file could not be decoded as an image."), 400

    detections = _classify_frame(image)
    success, jpeg = cv2.imencode(".jpg", image)
    if not success:
        raise RuntimeError("Could not encode the annotated image.")

    return jsonify(
        kind="image",
        preview="data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
        detections=detections,
        animal_detections=len(detections),
        carnivore_detections=sum(item["carnivore"] for item in detections),
        class_counts=dict(Counter(item["class"] for item in detections)),
        carnivore_classes=sorted(CARNIVORE_CLASSES),
    )


def _video_response(file_storage, suffix):
    input_path = None
    output_path = RESULT_DIR / f"{uuid.uuid4().hex}.mp4"
    capture = None
    writer = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=suffix, dir=RESULT_DIR, delete=False
        ) as input_file:
            input_path = Path(input_file.name)
            file_storage.save(input_file)

        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            return jsonify(error="The uploaded file could not be opened as a video."), 400

        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            return jsonify(error="The uploaded video has invalid dimensions."), 400
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError("Could not initialize the annotated video encoder.")

        animal_count = 0
        carnivore_count = 0
        class_counts = Counter()
        frame_count = 0

        while True:
            success, frame = capture.read()
            if not success:
                break
            detections = _classify_frame(frame)
            frame_count += 1
            animal_count += len(detections)
            carnivore_count += sum(item["carnivore"] for item in detections)
            class_counts.update(item["class"] for item in detections)
            writer.write(frame)

        if frame_count == 0:
            return jsonify(error="The uploaded video contains no readable frames."), 400

        writer.release()
        writer = None
        result_id = uuid.uuid4().hex
        _video_results[result_id] = output_path
        return jsonify(
            kind="video",
            preview=f"/result/{result_id}",
            animal_detections=animal_count,
            carnivore_detections=carnivore_count,
            frames_processed=frame_count,
            class_counts=dict(class_counts),
            carnivore_classes=sorted(CARNIVORE_CLASSES),
        )
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if input_path is not None:
            input_path.unlink(missing_ok=True)
        if output_path.exists() and output_path not in _video_results.values():
            output_path.unlink()


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/detect")
def detect():
    uploaded_file = request.files.get("file")
    if uploaded_file is None or not uploaded_file.filename:
        return jsonify(error="Choose an image or video file first."), 400

    filename = secure_filename(uploaded_file.filename)
    extension = Path(filename).suffix.lower()
    if extension in IMAGE_EXTENSIONS:
        return _image_response(uploaded_file)
    if extension in VIDEO_EXTENSIONS:
        return _video_response(uploaded_file, extension)
    return jsonify(error="Unsupported file type. Choose an image or video."), 400


@app.get("/result/<result_id>")
def video_result(result_id):
    if not all(character in "0123456789abcdef" for character in result_id):
        return jsonify(error="Video result not found."), 404
    path = _video_results.get(result_id)
    if path is None or not path.is_file():
        return jsonify(error="Video result not found."), 404
    return send_file(path, mimetype="video/mp4", conditional=True)


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify(error="File is too large. The upload limit is 100 MB."), 413


@atexit.register
def _cleanup_results():
    for path in RESULT_DIR.iterdir():
        if path.is_file():
            path.unlink()
    RESULT_DIR.rmdir()


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")