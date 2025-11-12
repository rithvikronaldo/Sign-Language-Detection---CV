
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import argparse
import os
import signal
import sys
from collections import deque, Counter

_camera = None

def cleanup_camera():
    """Clean up camera resources"""
    global _camera
    try:
        if _camera is not None:
            _camera.release()
            _camera = None
    except:
        pass
    try:
        cv2.destroyAllWindows()
    except:
        pass

def signal_handler(sig, frame):
    """Handle interrupt signals"""
    print("\n\nInterrupted! Cleaning up...")
    cleanup_camera()
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

CSV_FILE = 'sign_language_data.csv'
MODEL_FILE = 'sign_language_model.h5'
NUM_LANDMARKS = 21  
LANDMARK_DIM = 2  
SEQUENCE_LENGTH = 30 
IMG_SIZE = 64  


class SignLanguageDetector:
    
    def __init__(self):
        self.model = None
        self.gesture_classes = []
        self.scaler = None
        
    def extract_landmarks(self, image):
        
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        results = hands.process(rgb_image)
        
        landmarks = None
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            landmarks = []
            for landmark in hand_landmarks.landmark:
                landmarks.append([landmark.x, landmark.y])
        
        return landmarks
    
    def collect_data(self, gesture_name, num_samples=100):
      
        print(f"\nCollecting data for gesture: {gesture_name}")
        print(f"Press 'SPACE' to capture a sample, 'Q' to quit")
        print(f"Target: {num_samples} samples")
        
        global _camera
        _camera = cv2.VideoCapture(0)
        cap = _camera
        if not cap.isOpened():
            print("Error: Could not open webcam")
            print("Please check:")
            print("  1. Camera permissions are granted")
            print("  2. No other application is using the camera")
            print("  3. Camera is connected and working")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        ret, test_frame = cap.read()
        if not ret:
            print("Error: Could not read from webcam")
            cap.release()
            return
        
        print("Camera initialized successfully!")
        print("Look for the 'Data Collection' window...")
        
        cv2.namedWindow('Data Collection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Data Collection', 800, 600)
        cv2.moveWindow('Data Collection', 100, 100)
        
        sample_count = 0
        data_rows = []
        
        while sample_count < num_samples:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Could not read frame from camera")
                break
            
            frame = cv2.flip(frame, 1)
            
            landmarks = self.extract_landmarks(frame)
            
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_image)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )
            
            cv2.putText(frame, f"Gesture: {gesture_name}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Samples: {sample_count}/{num_samples}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Press SPACE to capture, Q to quit", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if landmarks:
                cv2.putText(frame, "Hand detected!", (10, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "No hand detected", (10, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow('Data Collection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if cv2.getWindowProperty('Data Collection', cv2.WND_PROP_VISIBLE) < 1:
                print("\nWindow was closed by user")
                break
            
            if key == ord('q'):
                break
            elif key == ord(' ') and landmarks:
                row = []
                for lm in landmarks:
                    row.extend(lm)
                row.append(gesture_name)
                data_rows.append(row)
                sample_count += 1
                print(f"Captured sample {sample_count}/{num_samples}")
        
        cleanup_camera()
        
        if data_rows:
            columns = []
            for i in range(NUM_LANDMARKS):
                columns.extend([f'x{i}', f'y{i}'])
            columns.append('gesture')
            
            df_new = pd.DataFrame(data_rows, columns=columns)
            
            if os.path.exists(CSV_FILE):
                df_existing = pd.read_csv(CSV_FILE)
                df_combined = pd.concat([df_existing, df_new], ignore_index=True)
                df_combined.to_csv(CSV_FILE, index=False)
            else:
                df_new.to_csv(CSV_FILE, index=False)
            
            print(f"\nSaved {len(data_rows)} samples to {CSV_FILE}")
        else:
            print("\nNo data collected!")
    
    def build_model(self, num_classes):
       
        model = keras.Sequential([
            layers.Dense(128, activation='relu', input_shape=(NUM_LANDMARKS * LANDMARK_DIM,)),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self, epochs=50, validation_split=0.2):
        
        if not os.path.exists(CSV_FILE):
            print(f"Error: {CSV_FILE} not found. Please collect data first.")
            return
        
        print("\nLoading data from CSV...")
        df = pd.read_csv(CSV_FILE)
        
        if len(df) == 0:
            print("Error: No data found in CSV file.")
            return
        
        self.gesture_classes = sorted(df['gesture'].unique())
        num_classes = len(self.gesture_classes)
        
        print(f"Found {num_classes} gesture classes: {self.gesture_classes}")
        print(f"Total samples: {len(df)}")
        
        feature_columns = [col for col in df.columns if col != 'gesture']
        X = df[feature_columns].values
        y = df['gesture'].map({gesture: idx for idx, gesture in enumerate(self.gesture_classes)}).values
        
      
        self.scaler_mean = np.mean(X, axis=0)
        self.scaler_std = np.std(X, axis=0)
        self.scaler_std[self.scaler_std == 0] = 1  
        X = (X - self.scaler_mean) / self.scaler_std
        
        from collections import Counter
        class_counts = Counter(y)
        total_samples = len(y)
        class_weights = {}
        for class_idx in range(num_classes):
            class_weights[class_idx] = total_samples / (num_classes * class_counts[class_idx])
        
        print(f"\nClass weights: {class_weights}")
        
        print("\nBuilding model...")
        self.model = self.build_model(num_classes)
        
        print("\nTraining model...")
        print(f"Epochs: {epochs}, Validation split: {validation_split}")
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            validation_split=validation_split,
            batch_size=32,
            class_weight=class_weights,  
            verbose=1
        )
        
        self.model.save(MODEL_FILE)
        print(f"\nModel saved to {MODEL_FILE}")
        
        import pickle
        with open('gesture_classes.pkl', 'wb') as f:
            pickle.dump(self.gesture_classes, f)
        with open('scaler_mean.pkl', 'wb') as f:
            pickle.dump(self.scaler_mean, f)
        with open('scaler_std.pkl', 'wb') as f:
            pickle.dump(self.scaler_std, f)
        
        print("\nTraining completed!")
        print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
        print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
    
    def load_model(self):
        if not os.path.exists(MODEL_FILE):
            print(f"Error: {MODEL_FILE} not found. Please train the model first.")
            return False
        
        print("Loading model...")
        self.model = keras.models.load_model(MODEL_FILE)
        
        import pickle
        if os.path.exists('gesture_classes.pkl'):
            with open('gesture_classes.pkl', 'rb') as f:
                self.gesture_classes = pickle.load(f)
        if os.path.exists('scaler_mean.pkl'):
            with open('scaler_mean.pkl', 'rb') as f:
                self.scaler_mean = pickle.load(f)
        if os.path.exists('scaler_std.pkl'):
            with open('scaler_std.pkl', 'rb') as f:
                self.scaler_std = pickle.load(f)
        
        print(f"Model loaded successfully!")
        print(f"Gesture classes: {self.gesture_classes}")
        return True
    
    def predict_gesture(self, landmarks):
       
        if self.model is None or landmarks is None:
            return None, 0.0
        
        features = np.array([landmarks]).flatten().reshape(1, -1)
        
        if hasattr(self, 'scaler_mean') and hasattr(self, 'scaler_std'):
            features = (features - self.scaler_mean) / self.scaler_std
        
        predictions = self.model.predict(features, verbose=0)
        predicted_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_idx]
        
        predicted_gesture = self.gesture_classes[predicted_idx]
        
        return predicted_gesture, confidence
    
    def predict_live(self):
        if not self.load_model():
            return
        
        print("\nStarting live prediction...")
        print("Press 'Q' to quit")
        
        global _camera
        _camera = cv2.VideoCapture(0)
        cap = _camera
        if not cap.isOpened():
            print("Error: Could not open webcam")
            print("Please check camera permissions and connections")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        ret, test_frame = cap.read()
        if not ret:
            print("Error: Could not read from webcam")
            cap.release()
            return
        
        print("Camera initialized successfully!")
        print("Look for the 'Sign Language Detection' window...")
        
        cv2.namedWindow('Sign Language Detection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Sign Language Detection', 800, 600)
        cv2.moveWindow('Sign Language Detection', 100, 100)
        
        prediction_buffer = deque(maxlen=10)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            
            landmarks = self.extract_landmarks(frame)
            
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_image)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )
            
            if landmarks:
                predicted_gesture, confidence = self.predict_gesture(landmarks)
                
                if confidence > 0.5:  
                    prediction_buffer.append(predicted_gesture)
                
                if len(prediction_buffer) > 0:
                    most_common = Counter(prediction_buffer).most_common(1)[0]
                    final_prediction = most_common[0]
                    final_confidence = most_common[1] / len(prediction_buffer)
                    
                    text = f"Gesture: {final_prediction} ({final_confidence:.0%})"
                    text2 = f"Raw: {predicted_gesture} ({confidence:.2f})"
                    cv2.putText(frame, text, (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(frame, text2, (10, 70),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            else:
                cv2.putText(frame, "No hand detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow('Sign Language Detection', frame)
            
            try:
                if cv2.getWindowProperty('Sign Language Detection', cv2.WND_PROP_VISIBLE) < 1:
                    print("\nWindow was closed by user")
                    break
            except:
                pass
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nQuitting...")
                break
        
        cleanup_camera()
        print("\nLive prediction stopped.")


def main():
    parser = argparse.ArgumentParser(description='Sign Language Detection System')
    parser.add_argument('--mode', type=str, required=True,
                       choices=['collect', 'train', 'predict'],
                       help='Mode: collect (data), train (model), or predict (live)')
    parser.add_argument('--gesture', type=str, default='A',
                       help='Gesture name for data collection (default: A)')
    parser.add_argument('--samples', type=int, default=100,
                       help='Number of samples to collect (default: 100)')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs (default: 50)')
    
    args = parser.parse_args()
    
    detector = SignLanguageDetector()
    
    if args.mode == 'collect':
        detector.collect_data(args.gesture, args.samples)
    elif args.mode == 'train':
        detector.train_model(epochs=args.epochs)
    elif args.mode == 'predict':
        detector.predict_live()


if __name__ == '__main__':
    main()

