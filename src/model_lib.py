"""Shared model functions: winsorizing transform, logit and gradient-boosting constructors, evaluation metrics."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score


class Clip(BaseEstimator, TransformerMixin):
    """Winsorize at the 1% / 99% quantiles, learned on the training set only."""
    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lo_, self.hi_ = np.nanpercentile(X, 1, axis=0), np.nanpercentile(X, 99, axis=0)
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)


def logit(C):
    return make_pipeline(Clip(), SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000))


def hgb(p, seed=0):
    return HistGradientBoostingClassifier(learning_rate=p["lr"], max_leaf_nodes=p["leaves"],
                                          min_samples_leaf=p["min_leaf"], l2_regularization=p["l2"],
                                          max_features=p["max_feat"], max_iter=600, early_stopping=True,
                                          validation_fraction=0.15, n_iter_no_change=30, random_state=seed)


def metrics(y, s, top=0.10):
    y, s = np.asarray(y), np.asarray(s)
    k = max(int(round(len(s) * top)), 1)
    idx = np.argsort(-s)[:k]
    cap = y[idx].sum() / max(y.sum(), 1)
    prec = y[idx].mean()
    return dict(auc=round(roc_auc_score(y, s), 4), pr_auc=round(average_precision_score(y, s), 4),
                base_rate=round(y.mean(), 4), recall_top10=round(cap, 4), precision_top10=round(prec, 4),
                lift_top10=round(prec / y.mean(), 3), n=int(len(y)), n_pos=int(y.sum()))


