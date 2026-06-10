import cv2
import numpy as np
import os
from PIL import Image, ImageEnhance
import random
from sklearn.model_selection import train_test_split

class FacePreprocessor:
    def __init__(self, dataset_path='dataset', processed_path='processed'):
        self.dataset_path = dataset_path
        self.processed_path = processed_path
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        # Create processed directory
        if not os.path.exists(processed_path):
            os.makedirs(processed_path)

    def histogram_equalization(self, image):
        """Apply histogram equalization for illumination normalization"""
        # Convert to YUV color space
        img_yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
        # Equalize the Y channel
        img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
        # Convert back to BGR
        return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)

    def gamma_correction(self, image, gamma=1.2):
        """Apply gamma correction for illumination normalization"""
        # Build a lookup table mapping the pixel values [0, 255] to their adjusted gamma values
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        # Apply gamma correction using the lookup table
        return cv2.LUT(image, table)

    def align_face(self, image):
        """Simple face alignment by resizing (dlib not used for simplicity)"""
        # For now, just return the image as is
        # In full implementation, would use dlib landmarks
        return image

    def augment_image(self, image):
        """Apply data augmentation techniques"""
        augmented_images = [image]  # Include original

        # Rotation (-15 to 15 degrees)
        for angle in [-10, -5, 5, 10]:
            M = cv2.getRotationMatrix2D((image.shape[1]//2, image.shape[0]//2), angle, 1.0)
            rotated = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]))
            augmented_images.append(rotated)

        # Horizontal flip
        flipped = cv2.flip(image, 1)
        augmented_images.append(flipped)

        # Zoom (0.9 to 1.1 scale)
        for scale in [0.9, 1.1]:
            zoomed = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            if scale > 1.0:
                # Crop center
                h, w = zoomed.shape[:2]
                start_h = (h - image.shape[0]) // 2
                start_w = (w - image.shape[1]) // 2
                zoomed = zoomed[start_h:start_h+image.shape[0], start_w:start_w+image.shape[1]]
            else:
                # Pad
                h, w = zoomed.shape[:2]
                pad_h = (image.shape[0] - h) // 2
                pad_w = (image.shape[1] - w) // 2
                zoomed = cv2.copyMakeBorder(zoomed, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, value=[0,0,0])
            augmented_images.append(zoomed)

        # Brightness variation
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        for factor in [0.7, 1.3]:
            enhancer = ImageEnhance.Brightness(pil_image)
            brightened = enhancer.enhance(factor)
            brightened = cv2.cvtColor(np.array(brightened), cv2.COLOR_RGB2BGR)
            augmented_images.append(brightened)

        return augmented_images

    def detect_and_preprocess_face(self, image_path):
        """Detect face, normalize illumination, align, and augment"""
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            return []

        # Convert to grayscale for detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Detect faces using Haar Cascade
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        processed_faces = []

        for (x, y, w, h) in faces:
            # Extract face ROI
            face_roi = image[y:y+h, x:x+w]

            # Illumination normalization
            normalized = self.histogram_equalization(face_roi)
            normalized = self.gamma_correction(normalized)

            # Align face (simplified)
            aligned = self.align_face(normalized)

            # Resize to standard size (128x128)
            resized = cv2.resize(aligned, (128, 128))

            # Augment
            augmented = self.augment_image(resized)
            processed_faces.extend(augmented)

        return processed_faces

    def process_dataset(self):
        """Process entire dataset"""
        X = []
        y = []
        class_names = []

        # Get all person folders
        person_folders = [f for f in os.listdir(self.dataset_path) if os.path.isdir(os.path.join(self.dataset_path, f))]

        for label, person in enumerate(person_folders):
            person_path = os.path.join(self.dataset_path, person)
            class_names.append(person)

            print(f"Processing {person}...")

            # Process each image in person's folder
            for image_file in os.listdir(person_path):
                if image_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_path = os.path.join(person_path, image_file)
                    processed_faces = self.detect_and_preprocess_face(image_path)

                    for face in processed_faces:
                        X.append(face)
                        y.append(label)

        # Convert to numpy arrays
        X = np.array(X)
        y = np.array(y)

        if len(X) == 0:
            print("No faces found in dataset. Please add images to dataset/person1/, dataset/person2/, etc.")
            return None, None, None, None, []

        # Split into train/validation
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # Save processed data
        np.savez(os.path.join(self.processed_path, 'train_data.npz'), X=X_train, y=y_train)
        np.savez(os.path.join(self.processed_path, 'val_data.npz'), X=X_val, y=y_val)

        # Save class names
        with open(os.path.join(self.processed_path, 'class_names.txt'), 'w') as f:
            for name in class_names:
                f.write(name + '\n')

        print(f"Processed {len(X)} face images from {len(class_names)} classes")
        print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")

        return X_train, X_val, y_train, y_val, class_names

if __name__ == "__main__":
    preprocessor = FacePreprocessor()
    preprocessor.process_dataset()