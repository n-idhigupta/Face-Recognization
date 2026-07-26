# Face Recognition Attendance System

A real-time face recognition attendance tracker built with Python, OpenCV, and SQLite.

## Features
- 📷 Live webcam face recognition
- ✅ Automatic attendance marking (once per person per day)
- 👥 Register new people with face samples
- 📋 View & filter attendance logs
- 🗑  Manage registered people

## Project Structure
```
face_recognition_system/
├── app.py              # Main GUI application (run this)
├── database.py         # SQLite database layer
├── trainer.py          # Face sample capture & model training
├── requirements.txt    # Python dependencies
├── attendance.db       # SQLite DB (auto-created on first run)
├── face_model.yml      # Trained LBPH model (auto-created after training)
├── face_labels.pkl     # Label map (auto-created after training)
└── face_samples/       # Captured face images per person (auto-created)
    └── <person_id>/
        ├── 1.jpg
        └── ...
```

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

> **Important:** You need `opencv-contrib-python` (not just `opencv-python`)
> because it includes the LBPH face recognizer.

### 2. Run the app
```bash
python app.py
```

## How to Use

### Register a New Person
1. Go to **➕ Register Person** tab
2. Enter name and roll number
3. Click **📸 Capture Face Samples**
4. Look at the camera — it captures 50 samples automatically
5. Model retrains automatically after capture

### Mark Attendance (Live Recognition)
1. Go to **📷 Live Recognition** tab
2. Click **▶ Start Camera**
3. Faces are detected and matched in real time
4. Attendance is marked automatically (once per day per person)
5. Adjust the **Confidence Threshold** slider if needed:
   - Lower value = stricter (fewer false positives)
   - Higher value = more lenient (useful in poor lighting)

### View Attendance
- Go to **📋 Attendance Log**
- Filter by date (YYYY-MM-DD) or view all records

### Manage People
- Go to **👥 Manage People** to view or delete registered persons

## Notes
- Attendance is marked **once per day** per person (duplicate prevention built-in)
- Model uses **LBPH (Local Binary Patterns Histogram)** — lightweight and fast
- All data is stored locally in `attendance.db`
- Works best with good front-facing lighting
