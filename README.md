# ASL Alphabet Sign Language Detector

This project is a Python-based application that detects American Sign Language (ASL) alphabet signs using a pre-trained deep learning model from Hugging Face. It provides two modes of operation: real-time detection via webcam and static image analysis.

## Features

- **Real-time Webcam Detection:** Detects ASL signs live from your webcam feed with a visual overlay displaying the predicted sign and confidence score.
- **Static Image Analysis:** Allows you to input an image file path to predict the ASL sign contained in the image.
- **High-Performance Model:** Utilizes the `prithivMLmods/Alphabet-Sign-Language-Detection` model for accurate classification.
- **Visual Feedback:** Color-coded confidence indicators (Green for high confidence, Yellow for lower confidence).

## Prerequisites

Ensure you have Python installed (3.8 or higher recommended). You will need the following Python libraries:

- `opencv-python`
- `transformers`
- `pillow`
- `numpy`
- `torch` (or `tensorflow` depending on your preference, though `torch` is recommended for Hugging Face pipelines)

## Installation

1.  **Clone the repository** (if applicable) or download the source code.

2.  **Install the required dependencies:**

    ```bash
    pip install opencv-python transformers pillow numpy torch
    ```

    *Note: If you are using a GPU, ensure you install the appropriate version of PyTorch with CUDA support.*

## Usage

1.  **Run the application:**

    ```bash
    python main.py
    ```

2.  **Select a mode:**
    When prompted, enter the number corresponding to your desired mode:

    *   **Option 1: Real-time Webcam**
        *   The webcam feed will open.
        *   Point your hand clearly at the camera.
        *   The predicted sign and confidence score will be displayed on the screen.
        *   Press **'q'** to quit the webcam view.

    *   **Option 2: Static Image File**
        *   Enter the absolute or relative path to an image file (e.g., `test_images/A.jpg`).
        *   The application will print the predicted sign and confidence score to the console.

## How it Works

The application uses the Hugging Face `transformers` library to load an image classification pipeline.
- **Webcam Mode:** Captures frames from the camera, converts them to the format expected by the model, and runs inference every 5 frames to maintain performance.
- **Image Mode:** Loads an image from disk, converts it to RGB, and runs a single inference pass.

## Model Information

- **Model:** [prithivMLmods/Alphabet-Sign-Language-Detection](https://huggingface.co/prithivMLmods/Alphabet-Sign-Language-Detection)
- **Task:** Image Classification
