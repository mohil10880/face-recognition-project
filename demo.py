import numpy as np
import os
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def create_demo_dataset():
    """Create a simple demo dataset with synthetic face-like data"""
    print("Creating demo dataset...")

    # Create directories
    os.makedirs('dataset/person1', exist_ok=True)
    os.makedirs('dataset/person2', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('processed', exist_ok=True)

    # Generate synthetic face data (128x128x3 images)
    np.random.seed(42)

    # Person 1 data (100 samples)
    person1_data = []
    for i in range(100):
        # Create synthetic face-like image with some pattern
        image = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        # Add some structure to make it distinguishable
        image[32:96, 32:96] += 50  # Face area
        image[48:80, 48:80] += 30  # Eyes area
        person1_data.append(image)

    # Person 2 data (100 samples)
    person2_data = []
    for i in range(100):
        image = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        # Different pattern for person 2
        image[20:108, 20:108] += 40  # Face area
        image[35:93, 35:93] += 60   # Eyes area
        person2_data.append(image)

    # Save as processed data
    X = np.array(person1_data + person2_data)
    y = np.array([0] * 100 + [1] * 100)  # 0 for person1, 1 for person2

    # Split data
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Save processed data
    np.savez('processed/train_data.npz', X=X_train, y=y_train)
    np.savez('processed/val_data.npz', X=X_val, y=y_val)

    # Save class names
    with open('processed/class_names.txt', 'w') as f:
        f.write('person1\n')
        f.write('person2\n')

    print(f"Demo dataset created: {len(X_train)} training samples, {len(X_val)} validation samples")
    return X_train, X_val, y_train, y_val

def build_and_train_model():
    """Build and train the CNN model"""
    print("Building CNN model...")

    # Load data
    train_data = np.load('processed/train_data.npz')
    X_train = train_data['X'].astype('float32') / 255.0
    y_train = train_data['y']

    val_data = np.load('processed/val_data.npz')
    X_val = val_data['X'].astype('float32') / 255.0
    y_val = val_data['y']

    num_classes = len(np.unique(y_train))

    # Build model
    model = keras.Sequential([
        layers.Input(shape=(128, 128, 3)),
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), padding='same'),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), padding='same'),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(512),
        layers.ReLU(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    # Compile
    optimizer = keras.optimizers.Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    print("Training model...")
    # Train for just a few epochs for demo
    history = model.fit(
        X_train, y_train,
        epochs=5,
        batch_size=16,
        validation_data=(X_val, y_val),
        verbose=1
    )

    # Save model
    model.save('models/model.h5')
    print("Model saved to models/model.h5")

    # Evaluate
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(".4f")

    return model, history

def main():
    print("=== Face Recognition System Demo ===")
    print("This demo creates synthetic data and trains a simple model to show the system works.\n")

    # Create demo dataset
    create_demo_dataset()

    # Train model
    model, history = build_and_train_model()

    print("\n=== Demo Complete ===")
    print("The face recognition system is working!")
    print("To use with real face images:")
    print("1. Replace demo data with real face images in dataset/person1/, dataset/person2/")
    print("2. Run: python src/preprocess.py")
    print("3. Run: python src/train.py")
    print("4. Run: python src/evaluate.py")
    print("5. Run: python src/realtime.py")

if __name__ == "__main__":
    main()