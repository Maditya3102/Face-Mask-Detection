import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import legacy as legacy_optimizers
import os
import urllib.request
from pathlib import Path

def download_file(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename)
        print("Download complete!")

def load_or_train_model():
    model_path = "mask_detector_model.h5"
    model_url = "https://github.com/chandrikadeb7/Face-Mask-Detection/raw/master/mask_detector.model"
    
    # Try to download pre-trained model
    try:
        download_file(model_url, model_path)
        from tensorflow.keras.models import load_model
        model = load_model(model_path, compile=False)
        print("Loaded pre-trained mask detection model")
        return model
    except Exception as e:
        print(f"Could not load pre-trained model: {e}")
        print("Creating a new model with correct input shape...")
        return create_model(input_shape=(224, 224, 3))  # Update input shape here

# Update the create_model function to accept input_shape parameter
def create_model(input_shape=(224, 224, 3)):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(2, activation='softmax')
    ])
    model.compile(optimizer=legacy_optimizers.Adam(learning_rate=0.001),
                loss='categorical_crossentropy',
                metrics=['accuracy'])
    return model

def main():
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    # Load or create model
    print("Loading model...")
    model = load_or_train_model()
    
    # Load Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        print("Error loading face detection model.")
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to capture frame")
                break

            # Convert to grayscale for face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)

            for (x, y, w, h) in faces:
                # Extract face ROI
                face_roi = frame[y:y+h, x:x+w]
                
                # Skip if face ROI is too small
                if face_roi.size == 0:
                    continue
                
                try:
                    # Preprocess face for mask detection
                    face_img = cv2.resize(face_roi, (224, 224))
                    face_img = face_img.astype("float32") / 255.0
                    face_img = np.expand_dims(face_img, axis=0)
                    
                    # Predict mask
                    (mask, withoutMask) = model.predict(face_img, verbose=0)[0]
                    
                    # Determine label and color
                    label = "Mask" if mask > withoutMask else "No Mask"
                    color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
                    
                    # Include probability in the label
                    label = f"{label}: {max(mask, withoutMask) * 100:.1f}%"
                    
                except Exception as e:
                    print(f"Prediction error: {e}")
                    label = "Error"
                    color = (0, 0, 255)
                
                # Draw rectangle and label
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, label, (x, y-10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Show the frame
            cv2.imshow('Face Mask Detection', frame)
            
            # Break the loop on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()