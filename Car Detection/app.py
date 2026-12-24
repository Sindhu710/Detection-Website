
import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="TrafficVision AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# 2. CUSTOM UI
# =========================================================

st.markdown(
    """
    <style>
    .stApp {
        background: #f7f9fc;
    }

    .block-container {
        max-width: 1100px;
        padding: 1.5rem 1.5rem 3rem 1.5rem;
        margin-left: 24px;
        margin-right: auto;
    }

    h1, h2, h3 {
        color: #172033;
    }

    .subtitle {
        color: #65738b;
        font-size: 16px;
        margin-bottom: 22px;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e5eaf2;
        padding: 16px;
        border-radius: 12px;
    }

    div[data-testid="stFileUploader"] {
        background: white;
        border: 1px solid #e5eaf2;
        padding: 14px;
        border-radius: 12px;
    }

    div.stButton > button,
    div.stDownloadButton > button {
        border-radius: 9px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. MODEL
# =========================================================

@st.cache_resource
def load_model():
    # CPU-compatible model; no CUDA installation required.
    return YOLO("yolo11m.pt")


CLASS_NAMES = {
    0: "Person",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

ALLOWED_CLASSES = set(CLASS_NAMES.keys())


# =========================================================
# 4. CAR COLOUR ESTIMATION
# =========================================================

def estimate_colour(image, box):
    """
    Estimate the dominant car paint colour from a central crop.
    This is image processing, not a separately trained classifier.
    """

    height, width = image.shape[:2]
    x1, y1, x2, y2 = map(int, box)

    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width))
    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height))

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        return "Unknown"

    crop_h, crop_w = crop.shape[:2]

    if crop_h < 5 or crop_w < 5:
        return "Unknown"

    # Focus on the middle portion of the detected vehicle.
    crop = crop[
        int(crop_h * 0.20):int(crop_h * 0.75),
        int(crop_w * 0.10):int(crop_w * 0.90),
    ]

    if crop.size == 0:
        return "Unknown"

    # Resize for more consistent pixel sampling.
    crop = cv2.resize(crop, (64, 64))

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # Exclude extremely dark pixels and some low-value reflections.
    valid = value > 25

    if np.count_nonzero(valid) < 20:
        return "Unknown"

    h = hue[valid].astype(np.float32)
    s = saturation[valid].astype(np.float32)
    v = value[valid].astype(np.float32)

    median_s = float(np.median(s))
    median_v = float(np.median(v))

    # Neutral colours have low saturation.
    if median_s < 35:
        if median_v < 65:
            return "Black"
        elif median_v < 125:
            return "Grey"
        elif median_v < 190:
            return "Silver/Grey"
        return "White"

    # Use saturated pixels to estimate the dominant paint hue.
    saturated = s > 40

    if np.count_nonzero(saturated) < 10:
        return "Silver/Grey" if median_v < 190 else "White"

    selected_hues = h[saturated]
    selected_s = s[saturated]

    # Weighted hue histogram.
    hist = np.zeros(180, dtype=np.float32)

    hue_bins = np.clip(
        np.rint(selected_hues).astype(int),
        0,
        179,
    )

    np.add.at(hist, hue_bins, selected_s)

    dominant_hue = int(np.argmax(hist))

    if dominant_hue < 10 or dominant_hue >= 170:
        return "Red"

    if dominant_hue < 22:
        return "Orange/Brown"

    if dominant_hue < 35:
        return "Yellow"

    if dominant_hue < 85:
        return "Green"

    if dominant_hue < 130:
        return "Blue"

    if dominant_hue < 155:
        return "Purple"

    return "Red"


# =========================================================
# 5. DRAW DETECTIONS
# =========================================================

def get_box_colour(class_id, car_colour=None):
    # OpenCV uses BGR colours.
    if class_id == 0:
        return (60, 180, 75)

    if class_id == 2:
        if car_colour == "Blue":
            return (255, 100, 30)
        return (40, 70, 230)

    if class_id == 3:
        return (0, 165, 255)

    if class_id == 5:
        return (180, 80, 180)

    if class_id == 7:
        return (0, 200, 255)

    return (255, 255, 255)


def draw_detection(image, box, label, colour):
    x1, y1, x2, y2 = map(int, box)

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        colour,
        2,
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2

    (text_w, text_h), baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        thickness,
    )

    label_y = max(y1, text_h + 8)

    cv2.rectangle(
        image,
        (x1, label_y - text_h - 8),
        (x1 + text_w + 8, label_y + baseline - 4),
        colour,
        -1,
    )

    cv2.putText(
        image,
        label,
        (x1 + 4, label_y - 5),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


# =========================================================
# 6. CLASS-AWARE DUPLICATE SUPPRESSION
# =========================================================

def suppress_duplicates(detections, threshold=0.50):
    """
    Remove overlapping detections of the same class.
    Detections belonging to different classes are handled separately.
    """

    final_detections = []

    for class_id in ALLOWED_CLASSES:
        items = [
            d for d in detections
            if d["class_id"] == class_id
        ]

        if not items:
            continue

        boxes = []
        scores = []

        for item in items:
            x1, y1, x2, y2 = item["box"]

            boxes.append([
                int(x1),
                int(y1),
                max(1, int(x2 - x1)),
                max(1, int(y2 - y1)),
            ])

            scores.append(float(item["confidence"]))

        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            score_threshold=0.0,
            nms_threshold=float(threshold),
        )

        if len(indices) > 0:
            for index in np.array(indices).flatten():
                final_detections.append(items[int(index)])

    return final_detections


# =========================================================
# 7. DETECT OBJECTS USING OVERLAPPING TILES
# =========================================================

def detect_objects(
    image,
    model,
    confidence=0.20,
    tile_size=640,
    inference_size=960,
    overlap=0.20,
    nms_threshold=0.50,
):
    original = image.copy()
    height, width = image.shape[:2]

    tile_size = max(320, int(tile_size))
    overlap = min(max(float(overlap), 0.0), 0.5)

    stride = max(1, int(tile_size * (1 - overlap)))

    x_starts = list(range(
        0,
        max(width - tile_size, 0) + 1,
        stride,
    ))

    y_starts = list(range(
        0,
        max(height - tile_size, 0) + 1,
        stride,
    ))

    if not x_starts or x_starts[-1] + tile_size < width:
        x_starts.append(max(0, width - tile_size))

    if not y_starts or y_starts[-1] + tile_size < height:
        y_starts.append(max(0, height - tile_size))

    detections = []

    for y_start in sorted(set(y_starts)):
        for x_start in sorted(set(x_starts)):
            x_end = min(x_start + tile_size, width)
            y_end = min(y_start + tile_size, height)

            tile = image[y_start:y_end, x_start:x_end]

            if tile.size == 0:
                continue

            result = model.predict(
                source=tile,
                imgsz=inference_size,
                conf=confidence,
                iou=0.65,
                max_det=1000,
                device="cpu",
                verbose=False,
            )[0]

            if result.boxes is None:
                continue

            for prediction in result.boxes:
                class_id = int(prediction.cls.item())
                score = float(prediction.conf.item())

                if class_id not in ALLOWED_CLASSES:
                    continue

                x1, y1, x2, y2 = (
                    prediction.xyxy[0].cpu().numpy().tolist()
                )

                # Convert tile coordinates into image coordinates.
                x1 += x_start
                x2 += x_start
                y1 += y_start
                y2 += y_start

                x1 = max(0.0, min(float(x1), width - 1.0))
                x2 = max(0.0, min(float(x2), width - 1.0))
                y1 = max(0.0, min(float(y1), height - 1.0))
                y2 = max(0.0, min(float(y2), height - 1.0))

                if x2 <= x1 or y2 <= y1:
                    continue

                detections.append({
                    "box": [x1, y1, x2, y2],
                    "class_id": class_id,
                    "confidence": score,
                })

    final_detections = suppress_duplicates(
        detections,
        threshold=nms_threshold,
    )

    annotated = original.copy()
    rows = []

    for index, detection in enumerate(final_detections, start=1):
        box = detection["box"]
        class_id = detection["class_id"]
        score = detection["confidence"]

        class_name = CLASS_NAMES[class_id]
        car_colour = None

        if class_id == 2:
            car_colour = estimate_colour(original, box)

        colour = get_box_colour(class_id, car_colour)

        label = f"{class_name} {score:.2f}"

        if car_colour:
            label += f" | {car_colour}"

        draw_detection(
            annotated,
            box,
            label,
            colour,
        )

        x1, y1, x2, y2 = box

        rows.append({
            "ID": index,
            "Object": class_name,
            "Colour": car_colour if car_colour else "N/A",
            "Confidence": round(score, 4),
            "X1": round(x1, 1),
            "Y1": round(y1, 1),
            "X2": round(x2, 1),
            "Y2": round(y2, 1),
        })

    results_df = pd.DataFrame(
        rows,
        columns=[
            "ID",
            "Object",
            "Colour",
            "Confidence",
            "X1",
            "Y1",
            "X2",
            "Y2",
        ],
    )

    counts = {
        "Cars": 0,
        "Buses": 0,
        "Trucks": 0,
        "Motorcycles": 0,
        "People": 0,
    }

    for detection in final_detections:
        class_id = detection["class_id"]

        if class_id == 0:
            counts["People"] += 1
        elif class_id == 2:
            counts["Cars"] += 1
        elif class_id == 3:
            counts["Motorcycles"] += 1
        elif class_id == 5:
            counts["Buses"] += 1
        elif class_id == 7:
            counts["Trucks"] += 1

    return annotated, results_df, counts


# =========================================================
# 8. UTILITIES
# =========================================================

def bgr_to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def image_to_jpeg_bytes(image):
    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not success:
        raise ValueError("Could not encode image.")

    return encoded.tobytes()


def show_count_metrics(counts):
    columns = st.columns(5)

    for column, (name, value) in zip(columns, counts.items()):
        column.metric(name, value)


def show_count_chart(counts):
    chart_df = pd.DataFrame({
        "Object": list(counts.keys()),
        "Count": list(counts.values()),
    }).set_index("Object")

    st.bar_chart(chart_df)


# =========================================================
# 9. APPLICATION HEADER
# =========================================================

st.title("🚗 TrafficVision AI")

st.markdown(
    """
    <div class="subtitle">
    Vehicle detection · Car colour estimation · Traffic counting
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "Analyse traffic images and videos to detect cars, buses, "
    "trucks, motorcycles, and people."
)


# =========================================================
# 10. DETECTION SETTINGS
# =========================================================

with st.expander("Detection settings", expanded=False):

    confidence = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.80,
        value=0.20,
        step=0.05,
        help="Lower values detect more candidates but can increase false positives.",
    )

    inference_size = st.select_slider(
        "Inference resolution",
        options=[640, 800, 960, 1024],
        value=960,
        help="Higher resolution may help small-object detection but takes longer.",
    )

    tile_size = st.select_slider(
        "Tile size",
        options=[480, 640, 800, 960],
        value=640,
    )

    overlap_percent = st.slider(
        "Tile overlap (%)",
        min_value=0,
        max_value=40,
        value=20,
        step=5,
    )

    nms_threshold = st.slider(
        "Duplicate suppression threshold",
        min_value=0.30,
        max_value=0.70,
        value=0.50,
        step=0.05,
        help="Higher values suppress fewer overlapping boxes.",
    )


# =========================================================
# 11. SELECT ANALYSIS MODE
# =========================================================

mode = st.radio(
    "Choose analysis type",
    ["Image detection", "Video detection"],
    horizontal=True,
)

st.divider()


# =========================================================
# 12. IMAGE DETECTION
# =========================================================

if mode == "Image detection":

    uploaded_image = st.file_uploader(
        "Upload a traffic image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="image_upload",
    )

    if uploaded_image is not None:

        file_bytes = np.frombuffer(
            uploaded_image.getvalue(),
            dtype=np.uint8,
        )

        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            st.error("Could not read the image. Please upload another file.")

        else:
            st.image(
                bgr_to_rgb(image),
                caption="Original image",
                width="stretch",
            )

            if st.button(
                "Run traffic detection",
                type="primary",
                width="stretch",
            ):

                try:
                    with st.spinner(
                        "Loading model and analysing the image..."
                    ):
                        model = load_model()

                        annotated, results_df, counts = detect_objects(
                            image=image,
                            model=model,
                            confidence=confidence,
                            tile_size=tile_size,
                            inference_size=inference_size,
                            overlap=overlap_percent / 100,
                            nms_threshold=nms_threshold,
                        )

                    st.success("Image analysis completed.")

                    st.subheader("Traffic summary")
                    show_count_metrics(counts)

                    original_col, result_col = st.columns(2)

                    with original_col:
                        st.markdown("**Original image**")
                        st.image(
                            bgr_to_rgb(image),
                            width="stretch",
                        )

                    with result_col:
                        st.markdown("**Detected objects**")
                        st.image(
                            bgr_to_rgb(annotated),
                            width="stretch",
                        )

                    st.subheader("Object count chart")
                    show_count_chart(counts)

                    st.subheader("Detection details")

                    if results_df.empty:
                        st.warning(
                            "No supported objects were detected. "
                            "Try another image or adjust the confidence threshold."
                        )
                    else:
                        st.dataframe(
                            results_df,
                            width="stretch",
                            hide_index=True,
                        )

                    st.download_button(
                        "Download detection CSV",
                        data=results_df.to_csv(index=False).encode("utf-8"),
                        file_name="traffic_detection_results.csv",
                        mime="text/csv",
                        width="stretch",
                    )

                    st.download_button(
                        "Download annotated image",
                        data=image_to_jpeg_bytes(annotated),
                        file_name="traffic_annotated.jpg",
                        mime="image/jpeg",
                        width="stretch",
                    )

                except Exception as error:
                    st.error(f"Image analysis failed: {error}")


# =========================================================
# 13. VIDEO DETECTION
# =========================================================

else:

    uploaded_video = st.file_uploader(
        "Upload a traffic video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload",
    )

    if uploaded_video is not None:

        video_bytes = uploaded_video.getvalue()
        st.video(video_bytes)

        if st.button(
            "Process traffic video",
            type="primary",
            width="stretch",
        ):

            input_path = None
            output_path = None
            capture = None
            writer = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4",
                ) as input_file:
                    input_file.write(video_bytes)
                    input_path = input_file.name

                capture = cv2.VideoCapture(input_path)

                if not capture.isOpened():
                    raise ValueError("Could not open the uploaded video.")

                fps = capture.get(cv2.CAP_PROP_FPS)
                width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

                if not fps or fps <= 0 or fps > 240:
                    fps = 25.0

                if width <= 0 or height <= 0:
                    raise ValueError("Invalid video dimensions.")

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4",
                ) as output_file:
                    output_path = output_file.name

                writer = cv2.VideoWriter(
                    output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )

                if not writer.isOpened():
                    raise ValueError("Could not create the output video.")

                model = load_model()

                progress_bar = st.progress(0)
                status_text = st.empty()

                frame_number = 0

                peak_counts = {
                    "Cars": 0,
                    "Buses": 0,
                    "Trucks": 0,
                    "Motorcycles": 0,
                    "People": 0,
                }

                latest_counts = peak_counts.copy()
                frame_rows = []

                while True:
                    success, frame = capture.read()

                    if not success:
                        break

                    annotated, frame_results, counts = detect_objects(
                        image=frame,
                        model=model,
                        confidence=confidence,
                        tile_size=tile_size,
                        inference_size=inference_size,
                        overlap=overlap_percent / 100,
                        nms_threshold=nms_threshold,
                    )

                    writer.write(annotated)

                    frame_number += 1
                    latest_counts = counts.copy()

                    for key, value in counts.items():
                        peak_counts[key] = max(
                            peak_counts[key],
                            value,
                        )

                    frame_rows.append({
                        "Frame": frame_number,
                        **counts,
                        "Total detections": sum(counts.values()),
                    })

                    if total_frames > 0:
                        progress_bar.progress(
                            min(frame_number / total_frames, 1.0)
                        )

                    status_text.write(
                        f"Processed {frame_number}"
                        + (
                            f" / {total_frames} frames"
                            if total_frames > 0
                            else " frames"
                        )
                    )

                capture.release()
                capture = None

                writer.release()
                writer = None

                if frame_number == 0:
                    raise ValueError("No readable frames found in the video.")

                progress_bar.progress(1.0)
                status_text.success(
                    f"Completed processing {frame_number} frames."
                )

                st.success("Video analysis completed.")

                st.subheader("Peak count in a single frame")
                show_count_metrics(peak_counts)

                st.caption(
                    "Peak counts show the maximum number visible in one frame. "
                    "They do not represent unique vehicles across the video."
                )

                st.subheader("Last frame counts")
                show_count_chart(latest_counts)

                frame_df = pd.DataFrame(frame_rows)

                st.subheader("Frame-by-frame counts")
                st.dataframe(
                    frame_df,
                    width="stretch",
                    hide_index=True,
                )

                st.download_button(
                    "Download frame counts CSV",
                    data=frame_df.to_csv(index=False).encode("utf-8"),
                    file_name="traffic_video_frame_counts.csv",
                    mime="text/csv",
                    width="stretch",
                )

                with open(output_path, "rb") as video_file:
                    output_bytes = video_file.read()

                st.subheader("Annotated video")
                st.video(output_bytes)

                st.download_button(
                    "Download annotated video",
                    data=output_bytes,
                    file_name="traffic_annotated.mp4",
                    mime="video/mp4",
                    width="stretch",
                )

            except Exception as error:
                st.error(f"Video processing failed: {error}")

            finally:
                if capture is not None:
                    capture.release()

                if writer is not None:
                    writer.release()

                for path in (input_path, output_path):
                    if path and os.path.exists(path):
                        try:
                            os.remove(path)
                        except OSError:
                            pass


# =========================================================
# 14. FOOTER
# =========================================================

st.divider()

st.caption(
    "TrafficVision AI | YOLO object detection with CPU inference. "
    "Car colours are estimated using HSV image processing. "
    "Results depend on image quality, lighting, camera angle, "
    "object size, and model confidence."
)
