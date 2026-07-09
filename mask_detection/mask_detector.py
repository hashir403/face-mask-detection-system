import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

class MaskDetector:
    def __init__(self, model_path):
        """
        Initialize the mask detector with trained CNN model
        """
        self.model = load_model(model_path)
        
        # Your model expects 128x128 RGB images
        self.target_size = (128, 128)
        
        # Face detector (Haar Cascade)
        self.face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Try MediaPipe for better face detection
        try:
            import mediapipe as mp
            self.use_mediapipe = True
            self.mp_face_detection = mp.solutions.face_detection
            self.mediapipe_detection = self.mp_face_detection.FaceDetection(min_detection_confidence=0.5)
            print("MediaPipe available, using it for face detection")
        except:
            self.use_mediapipe = False
            print("MediaPipe not available, using Haar Cascade only")
        
    def preprocess_face(self, face_img):
        """
        Preprocess face image for model prediction
        Your model expects: 128x128 RGB images normalized to [0,1]
        """
        # Resize to 128x128 (your model's expected size)
        face_resized = cv2.resize(face_img, self.target_size)
        
        # Convert BGR to RGB (your model expects RGB)
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
        
        # Normalize pixel values to [0, 1]
        face_normalized = face_rgb / 255.0
        
        # Add batch dimension
        face_input = np.expand_dims(face_normalized, axis=0)
        
        return face_input
    
    def detect_faces_haar(self, frame):
        """
        Detect faces using Haar Cascade
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(60, 60)
        )
        return faces
    
    def detect_faces_mediapipe(self, frame):
        """
        Detect faces using MediaPipe (more accurate)
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.mediapipe_detection.process(rgb_frame)
        faces = []
        
        if results.detections:
            h, w, _ = frame.shape
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                faces.append((x, y, width, height))
        
        return faces
    
    def predict_mask(self, face_img):
        """
        Predict if face has mask or not
        """
        processed_face = self.preprocess_face(face_img)
        prediction = self.model.predict(processed_face, verbose=0)
        
        # Get raw value and convert to Python float
        raw_value = float(prediction[0][0])  # Ensure it's Python float
        
        # Use adjusted threshold (you can adjust this based on testing)
        threshold = 0.5  # Start with 0.5, adjust if needed
        
        if raw_value > threshold:
            confidence = raw_value
            return "Mask", confidence
        else:
            confidence = 1 - raw_value
            return "No Mask", confidence
    
    def detect_and_draw(self, frame):
        """
        Detect faces, predict mask status, draw bounding boxes
        """
        print(f"\n--- detect_and_draw called ---")
        print(f"Frame shape: {frame.shape}")
        
        # Make a copy to avoid modifying original
        frame_copy = frame.copy()
        
        # Choose face detection method
        if self.use_mediapipe:
            faces = self.detect_faces_mediapipe(frame_copy)
        else:
            faces = self.detect_faces_haar(frame_copy)
        
        print(f"Faces detected: {len(faces)}")
        
        results = []
        
        for i, (x, y, w, h) in enumerate(faces):
            print(f"\nFace {i+1}: position=({x},{y}), size=({w},{h})")
            
            # Ensure coordinates are within frame
            x, y = max(0, x), max(0, y)
            
            # Extract face ROI
            face_roi = frame_copy[y:y+h, x:x+w]
            
            if face_roi.size == 0:
                print(f"  ERROR: Empty face ROI")
                continue
            
            print(f"  Face ROI shape: {face_roi.shape}")
            
            try:
                # Predict mask status
                label, confidence = self.predict_mask(face_roi)
                print(f"  Prediction: {label} with confidence {confidence:.3f}")
                
                # Choose color
                color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
                
                # Draw bounding box
                cv2.rectangle(frame_copy, (x, y), (x+w, y+h), color, 2)
                
                # Draw label
                label_text = f"{label}: {confidence*100:.1f}%"
                label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(frame_copy, (x, y-30), (x+label_size[0], y), color, -1)
                cv2.putText(frame_copy, label_text, (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                results.append({
                    'bbox': (x, y, w, h),
                    'label': label,
                    'confidence': float(confidence)
                })
            except Exception as e:
                print(f"  Error processing face: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print(f"\nTotal results: {len(results)}")
        return frame_copy, results