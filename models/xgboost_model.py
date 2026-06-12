from xgboost import XGBClassifier, XGBRegressor
from models.base import BaseModel

class XGBoostModel(BaseModel):
    """Wrapper for XGBoost's Classifier and Regressor."""
    def __init__(self, target_type='classification', n_estimators=100, max_depth=5, learning_rate=0.05, random_state=42, **kwargs):
        super().__init__(target_type=target_type)
        if target_type == 'classification':
            self.model = XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                random_state=random_state,
                eval_metric='logloss',
                **kwargs
            )
        else:
            self.model = XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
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
