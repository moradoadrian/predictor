from lightgbm import LGBMClassifier, LGBMRegressor
import warnings
from models.base import BaseModel

# Suppress LightGBM warnings about verbosity
warnings.filterwarnings('ignore', category=UserWarning)

class LightGBMModel(BaseModel):
    """Wrapper for LightGBM's Classifier and Regressor."""
    def __init__(self, target_type='classification', n_estimators=100, max_depth=5, learning_rate=0.05, random_state=42, **kwargs):
        super().__init__(target_type=target_type)
        if target_type == 'classification':
            self.model = LGBMClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                random_state=random_state,
                verbose=-1,
                **kwargs
            )
        else:
            self.model = LGBMRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                random_state=random_state,
                verbose=-1,
                **kwargs
            )

    def train(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        if self.target_type != 'classification':
            raise AttributeError("predict_proba is only available for classification models.")
        return self.model.predict_proba(X)
