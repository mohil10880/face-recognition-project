# Face Recognition Project

A face recognition system for handling pose and lighting variations using image preprocessing and CNN-based classification.

## Overview

This repository contains the code required to build, train, evaluate, and run a face recognition model. The implementation uses OpenCV for face detection and TensorFlow/Keras for model training.

## Repository Structure

```
FaceRecognitionProject/
├── add_images.py                        # Capture or add new face images to dataset
├── capture_images.py                    # Capture face images from webcam
├── dataset/                             # User-provided training images
├── demo.py                              # Demo script for the existing model
├── enhanced_demo.py                     # Enhanced demo script
├── models/                              # Saved model files and output artifacts
├── processed/                           # Processed data files
├── requirements.txt                     # Python package dependencies
├── shape_predictor_68_face_landmarks.dat # Optional face alignment model
├── src/                                 # Core source modules
│   ├── evaluate.py                      # Evaluation logic and metrics
│   ├── preprocess.py                    # Preprocessing and augmentation
│   ├── realtime.py                      # Webcam-based recognition
│   └── train.py                         # Model training
├── utils/                               # Utility helpers
└── README.md                            # Project documentation
```

## Prerequisites

- Python 3.8 or higher
- pip
- Webcam for real-time recognition (optional)
- Recommended: virtual environment

## Setup

1. Create a virtual environment:

```bash
python -m venv venv
```

2. Activate the environment:

- Windows:
  ```bash
  venv\Scripts\activate
  ```
- macOS / Linux:
  ```bash
  source venv/bin/activate
  ```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Prepare the Dataset

Place face images in `dataset/` organized by person:

```
dataset/
  person1/
  person2/
  person3/
```

Each folder should contain several images of the same person.

## Run the Project

1. Preprocess images:

```bash
python src/preprocess.py
```

2. Train the model:

```bash
python src/train.py
```

3. Evaluate the model:

```bash
python src/evaluate.py
```

4. Run real-time face recognition:

```bash
python src/realtime.py
```

5. Optional demo scripts:

```bash
demo.py
enhanced_demo.py
```

## GitHub Deployment

This repository is prepared for GitHub deployment. To push the current code to GitHub:

```bash
git init
git add .
git commit -m "Initial project commit: add project files, README, and .gitignore"
git remote add origin https://github.com/mohil10880/face-recognition-project.git
git push -u origin main
```

> If your remote default branch is `master`, use `git push -u origin master` instead.

## Notes

- Large files and generated artifacts are excluded from version control via `.gitignore`.
- If the repository already contains work, make sure to pull remote changes before pushing.
- `shape_predictor_68_face_landmarks.dat` is optional and should be downloaded separately if required.

## Dependencies

- OpenCV
- TensorFlow / Keras
- NumPy
- scikit-learn
- Pillow
- matplotlib

## License

Reuse and adapt this project according to your needs.

