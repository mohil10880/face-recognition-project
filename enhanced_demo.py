import numpy as np
import os
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def create_enhanced_demo_dataset(num_classes=3, samples_per_class=150):
    """Create enhanced demo dataset with more classes and samples"""
    print(f"Creating enhanced demo dataset with {num_classes} classes, {samples_per_class} samples each...")

    # Create directories
    for i in range(num_classes):
        os.makedirs(f'dataset/person{i+1}', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('processed', exist_ok=True)

    # Generate synthetic face data with different patterns for each class
    np.random.seed(42)

    all_data = []
    all_labels = []

    for class_id in range(num_classes):
        class_data = []

        for i in range(samples_per_class):
            # Create base image
            image = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)

            # Add class-specific patterns
            if class_id == 0:  # Person 1: Central face pattern
                image[32:96, 32:96] += 60  # Face area
                image[48:80, 48:80] += 40  # Eyes area
                image[64:80, 56:72] += 30  # Nose area

            elif class_id == 1:  # Person 2: Offset pattern
                image[25:89, 40:104] += 55  # Face area
                image[41:73, 56:88] += 45  # Eyes area
                image[57:73, 64:80] += 35  # Nose area

            elif class_id == 2:  # Person 3: Different intensity pattern
                image[40:104, 25:89] += 50  # Face area
                image[56:88, 41:73] += 50  # Eyes area
                image[72:88, 49:65] += 40  # Nose area

            # Add some random variation
            noise = np.random.randint(-20, 20, (128, 128, 3), dtype=np.int16)
            image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            class_data.append(image)

        all_data.extend(class_data)
        all_labels.extend([class_id] * samples_per_class)

    X = np.array(all_data)
    y = np.array(all_labels)

    # Split data
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Save processed data
    np.savez('processed/train_data.npz', X=X_train, y=y_train)
    np.savez('processed/val_data.npz', X=X_val, y=y_val)

    # Save class names
    with open('processed/class_names.txt', 'w') as f:
        for i in range(num_classes):
            f.write(f'person{i+1}\n')

    print(f"Enhanced dataset created: {len(X_train)} training samples, {len(X_val)} validation samples")
    print(f"Classes: {num_classes}, Samples per class: {samples_per_class}")
    return X_train, X_val, y_train, y_val, num_classes

def build_enhanced_model(num_classes):
    """Build enhanced CNN model with more capacity"""
    print("Building enhanced CNN model...")

    model = keras.Sequential([
        layers.Input(shape=(128, 128, 3)),

        # Enhanced convolutional blocks
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        layers.Flatten(),
        layers.Dense(512),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Dropout(0.5),
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    return model

def train_enhanced_model(num_classes):
    """Train the enhanced model"""
    # Load data
    train_data = np.load('processed/train_data.npz')
    X_train = train_data['X'].astype('float32') / 255.0
    y_train = train_data['y']

    val_data = np.load('processed/val_data.npz')
    X_val = val_data['X'].astype('float32') / 255.0
    y_val = val_data['y']

    # Build model
    model = build_enhanced_model(num_classes)

    # Compile with different optimizer settings
    optimizer = keras.optimizers.Adam(learning_rate=0.0005, beta_1=0.9, beta_2=0.999)
    model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    print("Training enhanced model...")
    # Train for more epochs with different batch size
    history = model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=32,
        validation_data=(X_val, y_val),
        callbacks=[
            keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6),
            keras.callbacks.ModelCheckpoint('models/enhanced_model.h5', monitor='val_accuracy', save_best_only=True, mode='max')
        ],
        verbose=1
    )

    # Save final model
    model.save('models/enhanced_model.h5')
    print("Enhanced model saved to models/enhanced_model.h5")

    # Evaluate
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(".4f")

    return model, history

def main():
    print("=== Enhanced Face Recognition System Demo ===")
    print("Running with different inputs: 3 classes, 150 samples each, enhanced CNN architecture\n")

    # Create enhanced dataset
    X_train, X_val, y_train, y_val, num_classes = create_enhanced_demo_dataset(num_classes=3, samples_per_class=150)

    # Train enhanced model
    model, history = train_enhanced_model(num_classes)

    print("\n=== Enhanced Demo Complete ===")
    print("Key differences from previous run:")
    print("• 3 classes instead of 2")
    print("• 150 samples per class (450 total) instead of 100")
    print("• Enhanced CNN with batch normalization")
    print("• Deeper network (2 dense layers)")
    print("• Different optimizer settings")
    print("• More training epochs")

    print("\nTo use with real face images:")
    print("1. Replace demo data with real face images in dataset/person1/, dataset/person2/, dataset/person3/")
    print("2. Run: python src/preprocess.py")
    print("3. Run: python src/train.py")
    print("4. Run: python src/evaluate.py")
    print("5. Run: python src/realtime.py")

if __name__ == "__main__":
    main()