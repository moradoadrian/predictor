from sklearn.neural_network import MLPClassifier, MLPRegressor
from models.base import BaseModel

class DeepLearningModel(BaseModel):
    """Wrapper for a Multi-Layer Perceptron Deep Neural Network."""
    def __init__(self, target_type='classification', hidden_layer_sizes=(128, 64, 32), max_iter=500, random_state=42, **kwargs):
        super().__init__(target_type=target_type)
        if target_type == 'classification':
            self.model = MLPClassifier(
                hidden_layer_sizes=hidden_layer_sizes,
                activation='relu',
                solver='adam',
                max_iter=max_iter,
                random_state=random_state,
                early_stopping=True,
                validation_fraction=0.1,
                **kwargs
            )
        else:
            self.model = MLPRegressor(
                hidden_layer_sizes=hidden_layer_sizes,
                activation='relu',
                solver='adam',
                max_iter=max_iter,
                random_state=random_state,
                early_stopping=True,
                validation_fraction=0.1,
                **kwargs
            )

    def train(self, X, y):
        # Neural networks benefit heavily from scaled inputs.
        # We will handle scaling at the pipeline/training script level.
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        if self.target_type != 'classification':
            raise AttributeError("predict_proba is only available for classification models.")
        return self.model.predict_proba(X)
