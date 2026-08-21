import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
import numpy as np
from PIL import Image
import sys
import cv2  # For live capture
from tkinter import Tk, filedialog  # For file upload dialog
import os

# Load pre-trained MobileNetV2 model (trained on ImageNet)
model = MobileNetV2(weights='imagenet')

def identify_object(img_array):
    # Preprocess and predict
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    predictions = model.predict(img_array)
    decoded_predictions = decode_predictions(predictions, top=1)[0]
    class_name = decoded_predictions[0][1].capitalize()
    confidence = decoded_predictions[0][2] * 100
    if confidence > 50:
        return f"This image contains a {class_name}."
    else:
        return "Unable to identify the object with high confidence."

def upload_single_image():
    # Open file dialog for single image upload
    root = Tk()
    root.withdraw()  # Hide the main window
    file_path = filedialog.askopenfilename(title="Select an image", filetypes=[("Image files", "*.jpg *.jpeg *.png")])
    if file_path:
        img = Image.open(file_path).resize((224, 224))
        img_array = image.img_to_array(img)
        return [img_array]  # Return as list for consistency
    return []

def upload_dataset_images():
    # Open file dialog for multiple images (5-10 photos as dataset)
    root = Tk()
    root.withdraw()  # Hide the main window
    file_paths = filedialog.askopenfilenames(title="Select 5-10 images for dataset", filetypes=[("Image files", "*.jpg *.jpeg *.png")])
    img_arrays = []
    for file_path in file_paths[:10]:  # Limit to 10 for performance
        img = Image.open(file_path).resize((224, 224))
        img_array = image.img_to_array(img)
        img_arrays.append(img_array)
    return img_arrays

def capture_live_image():
    # Capture image from webcam
    cap = cv2.VideoCapture(0)  # 0 for default camera
    if not cap.isOpened():
        print("Error: Could not access camera.")
        return []
    print("Press 'c' to capture or 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break
        cv2.imshow('Live Capture - Press c to capture, q to quit', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):  # Capture on 'c' key
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((224, 224))
            img_array = image.img_to_array(img)
            cap.release()
            cv2.destroyAllWindows()
            return [img_array]  # Return as list
        elif key == ord('q'):  # Quit on 'q' key
            break
    cap.release()
    cv2.destroyAllWindows()
    return []

# Main execution with options
if __name__ == "__main__":
    print("Choose an option:")
    print("1: Upload a single image from file")
    print("2: Upload a dataset of 5-10 images from files")
    print("3: Capture a live image from camera")
    choice = input("Enter 1, 2, or 3: ").strip()
    
    img_arrays = []
    if choice == "1":
        img_arrays = upload_single_image()
    elif choice == "2":
        img_arrays = upload_dataset_images()
    elif choice == "3":
        img_arrays = capture_live_image()
    else:
        print("Invalid choice. Exiting.")
        sys.exit(1)
    
    if img_arrays:
        for i, img_array in enumerate(img_arrays, 1):
            result = identify_object(img_array)
            print(f"Image {i}: {result}")
    else:
        print("No images selected or captured.")
