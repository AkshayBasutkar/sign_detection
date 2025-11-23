import cv2
from transformers import pipeline
from PIL import Image
import numpy as np
import sys
import time

class ASLDetector:
    def __init__(self):
        print("⏳ Loading 'prithivMLmods/Alphabet-Sign-Language-Detection'... This may take a moment.")
        # Initialize the pipeline with the specific SigLIP model
        # We use device=-1 for CPU (default) or device=0 for GPU (if available/configured)
        try:
            self.classifier = pipeline(
                "image-classification", 
                model="prithivMLmods/Alphabet-Sign-Language-Detection"
            )
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            sys.exit(1)

    def predict_image(self, image_path):
        """
        Predicts the ASL sign from a static image file.
        """
        try:
            image = Image.open(image_path).convert("RGB")
            results = self.classifier(image)
            
            # Get top prediction
            top_result = results[0]
            label = top_result['label']
            score = top_result['score']
            
            print(f"\n📸 Image: {image_path}")
            print(f"🖐️ Predicted Sign: {label}")
            print(f"wm Confidence: {score:.2%}")
            return label, score
        except Exception as e:
            print(f"❌ Error processing image: {e}")
            return None, None

    def run_webcam(self):
        """
        Runs the detector on the webcam feed in real-time.
        """
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("❌ Could not open webcam.")
            return

        print("\n🎥 Webcam started!")
        print("Controls:")
        print("  - Press 'q' to quit")
        print("  - Point your hand clearly at the camera")
        
        frame_count = 0
        last_prediction = "Waiting..."
        last_score = 0.0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Optimization: Only predict every 5 frames to keep video smooth
            # Transformers can be heavy on CPU
            if frame_count % 5 == 0:
                # Convert OpenCV Image (BGR) to PIL Image (RGB)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)

                # Run inference
                results = self.classifier(pil_image)
                last_prediction = results[0]['label']
                last_score = results[0]['score']

            # Visualization: Draw a box and text
            # Creating a semi-transparent overlay for text
            height, width, _ = frame.shape
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, 60), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

            # Display Text
            text = f"Sign: {last_prediction} ({last_score:.0%})"
            
            # Color logic: Green if confident (>80%), Yellow if unsure
            color = (0, 255, 0) if last_score > 0.8 else (0, 255, 255)
            
            cv2.putText(frame, text, (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)

            # Show the frame
            cv2.imshow('ASL Alphabet Detector (Option 2)', frame)

            frame_count += 1
            
            # Quit on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    # Initialize detector
    detector = ASLDetector()

    # Simple Menu
    print("\n--- ASL Detection Mode ---")
    print("1. Real-time Webcam")
    print("2. Static Image File")
    
    choice = input("Enter choice (1 or 2): ").strip()

    if choice == "1":
        detector.run_webcam()
    elif choice == "2":
        path = input("Enter path to image file (e.g., image.jpg): ").strip()
        detector.predict_image(path)
    else:
        print("Invalid choice. Exiting.")