import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
import os

class ModelEvaluator:
    def __init__(self, model_path='models/enhanced_model.h5', processed_path='processed'):
        self.model_path = model_path
        self.processed_path = processed_path
        self.model = None
        self.class_names = []

    def load_model(self):
        """Load the trained model"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self.model = keras.models.load_model(self.model_path)
        print(f"Model loaded from {self.model_path}")

    def load_test_data(self):
        """Load validation data for evaluation"""
        val_data = np.load(os.path.join(self.processed_path, 'val_data.npz'))
        X_val = val_data['X']
        y_val = val_data['y']

        # Normalize pixel values
        X_val = X_val.astype('float32') / 255.0

        return X_val, y_val

    def load_class_names(self):
        """Load class names"""
        class_names_path = os.path.join(self.processed_path, 'class_names.txt')
        if os.path.exists(class_names_path):
            with open(class_names_path, 'r') as f:
                self.class_names = [line.strip() for line in f.readlines()]
        else:
            # Generate generic class names if file doesn't exist
            _, y_val = self.load_test_data()
            num_classes = len(np.unique(y_val))
            self.class_names = [f'Person_{i+1}' for i in range(num_classes)]

    def evaluate_model(self):
        """Evaluate model performance"""
        # Load data
        X_val, y_val = self.load_test_data()

        # Make predictions
        y_pred_prob = self.model.predict(X_val)
        y_pred = np.argmax(y_pred_prob, axis=1)

        # Calculate metrics
        accuracy = accuracy_score(y_val, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_val, y_pred, average='weighted')

        print("=== Model Evaluation Results ===")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print()

        # Detailed classification report
        print("=== Detailed Classification Report ===")
        report = classification_report(y_val, y_pred, target_names=self.class_names)
        print(report)

        return y_val, y_pred, accuracy, precision, recall, f1

    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45)
        plt.yticks(rotation=45)
        plt.tight_layout()

        # Save plot
        plt.savefig('models/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("Confusion matrix saved to models/confusion_matrix.png")

    def analyze_errors(self, y_true, y_pred, X_val):
        """Analyze prediction errors"""
        errors = []
        for i, (true, pred) in enumerate(zip(y_true, y_pred)):
            if true != pred:
                errors.append({
                    'index': i,
                    'true_class': self.class_names[true],
                    'predicted_class': self.class_names[pred],
                    'confidence': np.max(self.model.predict(X_val[i:i+1]))
                })

        # Sort by confidence (most confident wrong predictions first)
        errors.sort(key=lambda x: x['confidence'], reverse=True)

        print(f"\n=== Error Analysis ({len(errors)} misclassifications) ===")
        print("Top 10 most confident wrong predictions:")
        for i, error in enumerate(errors[:10]):
            print(f"{i+1}. True: {error['true_class']}, Predicted: {error['predicted_class']}, "
                  f"Confidence: {error['confidence']:.4f}")

        return errors

    def run_evaluation(self):
        """Run complete evaluation pipeline"""
        try:
            # Load model and data
            self.load_model()
            self.load_class_names()

            # Evaluate
            y_true, y_pred, acc, prec, rec, f1 = self.evaluate_model()

            # Plot confusion matrix
            self.plot_confusion_matrix(y_true, y_pred)

            # Load validation data for error analysis
            X_val, _ = self.load_test_data()

            # Analyze errors
            errors = self.analyze_errors(y_true, y_pred, X_val)

            # Save evaluation results
            results = {
                'accuracy': acc,
                'precision': prec,
                'recall': rec,
                'f1_score': f1,
                'num_errors': len(errors),
                'total_samples': len(y_true)
            }

            np.save('models/evaluation_results.npy', results)
            print("\nEvaluation results saved to models/evaluation_results.npy")

        except Exception as e:
            print(f"Error during evaluation: {str(e)}")
            return None

        return results

def main():
    evaluator = ModelEvaluator()
    results = evaluator.run_evaluation()

    if results:
        print("\n=== Final Results Summary ===")
        print(f"Accuracy: {results['accuracy']:.4f}")
        print(f"Precision: {results['precision']:.4f}")
        print(f"Recall: {results['recall']:.4f}")
        print(f"F1-Score: {results['f1_score']:.4f}")
        print(f"Misclassifications: {results['num_errors']}/{results['total_samples']}")

if __name__ == "__main__":
    main()