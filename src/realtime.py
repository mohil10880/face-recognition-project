import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import os

class RealTimeFaceRecognition:
    def __init__(self, model_path='models/enhanced_model.h5', processed_path='processed'):
        self.model_path = model_path
        self.processed_path = processed_path
        self.model = None
        self.class_names = []
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def load_model_and_classes(self):
        """Load trained model and class names"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self.model = keras.models.load_model(self.model_path)
        print(f"Model loaded from {self.model_path}")

        # Load class names
        class_names_path = os.path.join(self.processed_path, 'class_names.txt')
        if os.path.exists(class_names_path):
            with open(class_names_path, 'r') as f:
                self.class_names = [line.strip() for line in f.readlines()]
        else:
            # Generate generic class names
            self.class_names = [f'Person_{i+1}' for i in range(self.model.output_shape[1])]

        print(f"Loaded {len(self.class_names)} classes: {self.class_names}")

    def preprocess_face(self, face_image):
        """Preprocess detected face for prediction"""
        # Resize to model input size
        resized = cv2.resize(face_image, (128, 128))

        # Normalize pixel values
        normalized = resized.astype('float32') / 255.0

        # Add batch dimension
        preprocessed = np.expand_dims(normalized, axis=0)

        return preprocessed

    def recognize_face(self, face_image):
        """Recognize face using the trained model"""
        # Preprocess
        preprocessed = self.preprocess_face(face_image)

        # Predict
        predictions = self.model.predict(preprocessed, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])

        return predicted_class, confidence

    def draw_results(self, frame, x, y, w, h, predicted_class, confidence):
        """Draw recognition results on frame"""
        # Choose color based on confidence
        if confidence > 0.8:
            color = (0, 255, 0)  # Green for high confidence
        elif confidence > 0.5:
            color = (0, 255, 255)  # Yellow for medium confidence
        else:
            color = (0, 0, 255)  # Red for low confidence

        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # Draw label
        label = f"{self.class_names[predicted_class]}: {confidence:.2f}"
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    def run_recognition(self):
        """Run real-time face recognition"""
        # Initialize webcam
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Error: Could not open webcam")
            return

        print("Starting real-time face recognition...")
        print("Press 'q' to quit")

        frame_count = 0
        consecutive_failures = 0
        max_failures = 10
        start_time = cv2.getTickCount()
        fps = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                consecutive_failures += 1
                print(f"Error: Could not read frame ({consecutive_failures}/{max_failures})")
                
                if consecutive_failures >= max_failures:
                    print("Too many consecutive failures. Attempting to restart camera...")
                    cap.release()
                    cv2.waitKey(1000)  # Wait 1 second
                    
                    # Try to reopen camera
                    cap = cv2.VideoCapture(0)
                    if not cap.isOpened():
                        print("Failed to restart camera. Exiting...")
                        break
                    
                    consecutive_failures = 0
                    print("Camera restarted successfully")
                    continue
                
                cv2.waitKey(100)  # Wait 100ms before retry
                continue
            
            consecutive_failures = 0  # Reset on success

            frame_count += 1

            # Calculate FPS every 30 frames
            if frame_count % 30 == 0:
                current_time = cv2.getTickCount()
                time_diff = (current_time - start_time) / cv2.getTickFrequency()
                fps = 30 / time_diff
                start_time = current_time
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(50, 50)
            )

            # Process each detected face
            for (x, y, w, h) in faces:
                # Extract face ROI
                face_roi = frame[y:y+h, x:x+w]

                # Skip if face is too small
                if face_roi.shape[0] < 50 or face_roi.shape[1] < 50:
                    continue

                try:
                    # Recognize face
                    predicted_class, confidence = self.recognize_face(face_roi)

                    # Draw results
                    self.draw_results(frame, x, y, w, h, predicted_class, confidence)

                except Exception as e:
                    print(f"Error processing face: {str(e)}")
                    continue

            # Display frame count and FPS
            if frame_count % 30 == 0:  # Update every 30 frames
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Display frame
            cv2.imshow('Face Recognition', frame)

            # Check for quit key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("Real-time recognition stopped")

def main():
    try:
        recognizer = RealTimeFaceRecognition()
        recognizer.load_model_and_classes()
        recognizer.run_recognition()
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()