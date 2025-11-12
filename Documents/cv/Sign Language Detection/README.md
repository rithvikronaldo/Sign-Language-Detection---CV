# Sign Language Detection

A machine learning project for detecting sign language gestures using computer vision and deep learning.

## Prerequisites

- Python 3.8 or higher
- Webcam/camera access
- Virtual environment (recommended)

## Setup

1. **Clone or navigate to the project directory:**
   ```bash
   cd "Sign Language Detection"
   ```

2. **Create and activate a virtual environment (if not already created):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On macOS/Linux
   # or
   venv\Scripts\activate  # On Windows
   ```

3. **Install required dependencies:**
   ```bash
   pip install tensorflow keras opencv-python numpy pandas matplotlib scikit-learn
   ```

   Or if you have a requirements.txt file:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

1. **Activate the virtual environment:**
   ```bash
   source venv/bin/activate  # On macOS/Linux
   # or
   venv\Scripts\activate  # On Windows
   ```

2. **Run the main script:**
   ```bash
   python sign_language_detector.py
   ```
   
   *Note: If your main script has a different name, replace `sign_language_detector.py` with the actual filename.*

## Project Files

- `sign_language_model.h5` - Trained Keras/TensorFlow model
- `sign_language_data.csv` - Training/validation data
- `gesture_classes.pkl` - Gesture class labels
- `scaler_mean.pkl` - Preprocessing scaler mean values
- `scaler_std.pkl` - Preprocessing scaler standard deviation values
- `venv/` - Virtual environment directory

## Usage

Once the application is running:
- Position yourself in front of the camera
- Make sign language gestures with your hands
- The application will detect and display the recognized gesture

## Troubleshooting

- **Camera not working:** Ensure your camera permissions are enabled and no other application is using it
- **Import errors:** Make sure all dependencies are installed and the virtual environment is activated
- **Model loading errors:** Ensure all model files (`.h5`, `.pkl`) are in the project directory

## Requirements

The project uses the following main libraries:
- TensorFlow/Keras - Deep learning framework
- OpenCV - Computer vision and camera access
- NumPy - Numerical computations
- Pandas - Data handling
- scikit-learn - Machine learning utilities

