"""
trainer.py — Trains LBPH face recognizer from captured samples.
"""

import cv2
import numpy as np
import os
import pickle

SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "face_samples")
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "face_model.yml")
LABELS_PATH = os.path.join(os.path.dirname(__file__), "face_labels.pkl")


def train_model() -> int:
    """
    Scan face_samples/, train LBPH recognizer, save model + label map.
    Returns number of persons trained.
    """
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    face_data: list[np.ndarray] = []
    labels: list[int] = []
    label_map: dict[int, int] = {}   # label_int → person_id (folder name)

    if not os.path.exists(SAMPLES_DIR):
        return 0

    label_counter = 0
    for folder_name in sorted(os.listdir(SAMPLES_DIR)):
        folder_path = os.path.join(SAMPLES_DIR, folder_name)
        if not os.path.isdir(folder_path):
            continue

        try:
            person_id = int(folder_name)
        except ValueError:
            continue

        label_map[label_counter] = person_id
        image_files = [f for f in os.listdir(folder_path) if f.endswith(".jpg")]

        for img_file in image_files:
            img_path = os.path.join(folder_path, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            face_data.append(img)
            labels.append(label_counter)

        label_counter += 1

    if not face_data:
        return 0

    recognizer.train(face_data, np.array(labels))
    recognizer.save(MODEL_PATH)

    with open(LABELS_PATH, "wb") as f:
        pickle.dump(label_map, f)

    return label_counter


def load_model():
    """Load trained model and label map. Returns (recognizer, label_map) or (None, None)."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
        return None, None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    with open(LABELS_PATH, "rb") as f:
        label_map = pickle.load(f)

    return recognizer, label_map


def capture_samples(person_id: int, progress_callback=None) -> int:
    """
    Open webcam, capture 50 face samples for person_id.
    progress_callback(count, frame) is called each capture.
    Returns number of samples saved.
    """
    save_dir = os.path.join(SAMPLES_DIR, str(person_id))
    os.makedirs(save_dir, exist_ok=True)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    count = 0
    target = 50

    try:
        while count < target:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.3, minNeighbors=5, minSize=(80, 80)
            )

            for (x, y, w, h) in faces:
                count += 1
                face_roi = gray[y : y + h, x : x + w]
                face_roi = cv2.resize(face_roi, (200, 200))
                img_path = os.path.join(save_dir, f"{count}.jpg")
                cv2.imwrite(img_path, face_roi)

                # Draw rectangle on frame for visual feedback
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"Capturing: {count}/{target}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                if progress_callback:
                    progress_callback(count, frame)

                if count >= target:
                    break
            else:
                # No face detected frame — still pass for live preview
                if progress_callback:
                    progress_callback(count, frame)

    finally:
        cap.release()

    return count
