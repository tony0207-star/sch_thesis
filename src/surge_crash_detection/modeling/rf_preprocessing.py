"""Persistable preprocessing matching the research RF's original 18/26 schema."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CATEGORIES = {
    'premarket_or_regular': ('premarket', 'regular', '__MISSING__', '__OTHER__'),
    'surge_band': ('below_50pct', '50-100%', '100-200%', '200%+', '__MISSING__', '__OTHER__'),
}


class ResearchRFEncoder(TransformerMixin, BaseEstimator):
    """Fixed one-hot vocabulary and numeric NaNs; no fitted imputation/scaling."""

    def __init__(self, features):
        self.features = features

    def fit(self, X, y=None):
        self._validate(X)
        self.feature_names_in_ = np.asarray(self.features, dtype=object)
        self.n_features_in_ = len(self.features)
        return self

    def _validate(self, X):
        missing = set(self.features) - set(X.columns)
        if missing:
            raise ValueError(f'Missing required RF inputs: {sorted(missing)}')

    def transform(self, X):
        self._validate(X)
        numeric = [f for f in self.features if f not in CATEGORIES]
        parts = [X[numeric].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)]
        for col, levels in CATEGORIES.items():
            values = X[col].fillna('__MISSING__').astype(str)
            values = values.where(values.isin(levels), '__OTHER__')
            parts.append(np.column_stack([values.eq(v).to_numpy() for v in levels]).astype(np.float32))
        return np.column_stack(parts).astype(np.float32, copy=False)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f for f in self.features if f not in CATEGORIES] +
                          [f'{col}={v}' for col, levels in CATEGORIES.items() for v in levels], dtype=object)
