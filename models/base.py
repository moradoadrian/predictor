import joblib
from pathlib import Path

class BaseModel:
    """Interface for all prediction models in the system."""
    def __init__(self, target_type='classification'):
        self.target_type = target_type
        self.model = None

    def train(self, X, y):
        """Trains the model on features X and targets y."""
        raise NotImplementedError("Train method must be implemented.")

    def predict(self, X):
        """Predicts the target values for features X."""
        raise NotImplementedError("Predict method must be implemented.")

    def predict_proba(self, X):
        """Predicts target probabilities for classification tasks."""
        if self.target_type != 'classification':
            raise AttributeError("predict_proba is only available for classification models.")
        raise NotImplementedError("predict_proba method must be implemented.")

    def save(self, filepath):
        """Saves the trained model to a file."""
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, filepath)

    def load(self, filepath):
        """Loads a model from a file."""
        self.model = joblib.load(filepath)
        return self
