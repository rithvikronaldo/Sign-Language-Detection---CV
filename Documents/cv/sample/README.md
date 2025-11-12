# Sign Language Detector

A real-time sign language detection system using MediaPipe and TensorFlow.

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## How to Run

### 1. Collect Data
Collect training data for a gesture:
```bash
python sign_language_detector.py --mode collect --gesture A --samples 100
```
- Press `SPACE` to capture a sample
- Press `Q` to quit

### 2. Train Model
Train the model on collected data:
```bash
python sign_language_detector.py --mode train --epochs 50
```

### 3. Live Prediction
Run real-time sign language detection:
```bash
python sign_language_detector.py --mode predict
```
- Press `Q` to quit

## Requirements

- Webcam/camera access
- Python 3.7+
- See `requirements.txt` for package dependencies

