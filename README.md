# Real-Time Hand Gesture Recognition (MediaPipe + OpenCV)

Real-time webcam application that tracks up to 2 hands (21 landmarks per hand) using **MediaPipe Tasks (`HandLandmarker`)** in `VIDEO` mode and classifies **13 gestures** using orientation-invariant geometric rules with temporal smoothing.

## Supported Gestures (13)
- **Single-Hand (11):** Thumbs Up, Thumbs Down, Super (OK), Fist, Punch, Bye (spread/wave), Palm, Peace (crossed/close), Victory (V-sign), Pointing Up, Pointing Down
- **Two-Hand (2):** Love (heart hands), Pray (both open palms raised)

## Features
- Orientation-safe finger-extension checks using wrist-distance ratios (handles upside-down poses like *Thumbs Down* and *Pointing Down*)
- Temporal label smoothing (`deque` majority vote) and wrist-motion wave detection for *Bye*
- Live FPS readout, confidence score overlay, and one-key screenshot capture (`s`) to `outputs/`
- Auto-downloads `hand_landmarker.task` (~8 MB) on first run

## Tech Stack
- Python, OpenCV, MediaPipe Tasks (`HandLandmarker`), NumPy

## Run Locally
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python gesture_recognition.py
