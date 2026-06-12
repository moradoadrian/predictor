from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from models.base import BaseModel

class RandomForestModel(BaseModel):
    """Wrapper for Scikit-Learn's Random Forest Classifier and Regressor."""
    def __init__(self, target_type='classification', n_estimators=100, max_depth=8, random_state=42, **kwargs):
        super().__init__(target_type=target_type)
        if target_type == 'classification':
            self.model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                **kwargs
            )
        else:
            self.model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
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
