"""Estimators whose class path is part of the frozen joblib contract."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class ThresholdClassifier(ClassifierMixin, BaseEstimator):
    """Apply a fixed positive-class threshold chosen before the locked test evaluation."""

    def __init__(self, estimator=None, threshold: float = 0.5):
        self.estimator = estimator
        self.threshold = threshold

    def fit(self, X, y):
        if self.estimator is None:
            raise ValueError("estimator is required")
        self.estimator.fit(X, y)
        self.classes_ = np.asarray(self.estimator.classes_)
        if 1 not in list(self.classes_):
            raise ValueError("training labels must include the positive class")
        return self

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)

    def _positive_scores(self, X) -> np.ndarray:
        probabilities = self.estimator.predict_proba(X)
        index = list(self.estimator.classes_).index(1)
        return probabilities[:, index]

    def predict(self, X):
        return (self._positive_scores(X) >= self.threshold).astype(int)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags
