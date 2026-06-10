import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os

class FaceRecognitionModel:
    def __init__(self, input_shape=(128, 128, 3), num_classes=None):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None

    def build_model(self):
        """Build CNN model for face recognition"""
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=self.input_shape),

            # First convolutional block
            layers.Conv2D(32, (3, 3), padding='same'),
            layers.ReLU(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Second convolutional block
            layers.Conv2D(64, (3, 3), padding='same'),
            layers.ReLU(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Third convolutional block
            layers.Conv2D(128, (3, 3), padding='same'),
            layers.ReLU(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Fourth convolutional block
            layers.Conv2D(256, (3, 3), padding='same'),
            layers.ReLU(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Flatten and dense layers
            layers.Flatten(),
            layers.Dense(512),
            layers.ReLU(),
            layers.Dropout(0.5),

            # Output layer with softmax
            layers.Dense(self.num_classes, activation='softmax')
        ])

        return model

    def compile_model(self):
        """Compile the model with Adam optimizer"""
        optimizer = keras.optimizers.Adam(learning_rate=0.001)
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

    def load_data(self, processed_path='processed'):
        """Load preprocessed training and validation data"""
        # Load training data
        train_data = np.load(os.path.join(processed_path, 'train_data.npz'))
        X_train = train_data['X']
        y_train = train_data['y']

        # Load validation data
        val_data = np.load(os.path.join(processed_path, 'val_data.npz'))
        X_val = val_data['X']
        y_val = val_data['y']

        # Normalize pixel values to [0, 1]
        X_train = X_train.astype('float32') / 255.0
        X_val = X_val.astype('float32') / 255.0

        return X_train, X_val, y_train, y_val

    def train(self, epochs=50, batch_size=32):
        """Train the model"""
        # Load data
        X_train, X_val, y_train, y_val = self.load_data()

        # Determine number of classes
        self.num_classes = len(np.unique(y_train))

        # Build and compile model
        self.model = self.build_model()
        self.compile_model()

        print(f"Training model with {self.num_classes} classes...")
        print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")

        # Define callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ModelCheckpoint(
                'models/model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max'
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]

        # Train the model
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )

        # Save final model
        self.model.save('models/model.h5')
        print("Model saved to models/model.h5")

        return history

def main():
    # Create models directory if it doesn't exist
    if not os.path.exists('models'):
        os.makedirs('models')

    # Initialize and train model
    face_model = FaceRecognitionModel()
    history = face_model.train()

    print("Training completed!")
    print(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}")

if __name__ == "__main__":
    main()