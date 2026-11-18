"""Experimental fixed-backbone pair features; not a validated binding predictor."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

AA = 'ACDEFGHIKLMNPQRSTVWY'


def onehot(sequence):
    if not sequence or set(sequence) - set(AA):
        raise ValueError('Expected a nonempty standard amino-acid sequence')
    return np.eye(20)[[AA.index(a) for a in sequence]]


def features(h3, antigen, distances):
    """Parent-backbone CA contacts, no candidate predicted structures/labels.

    Pair types vary jointly with H3 sequence and antigen sequence. This is
    still a linear surrogate on a fixed geometry, not induced-fit modeling.
    """
    h, a = onehot(h3), onehot(antigen)
    d = np.asarray(distances, dtype=float)
    if d.shape != (len(h3), len(antigen)) or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError('Invalid H3-by-antigen distance matrix')
    weights = (d < 8.0).astype(float)
    if weights.sum() == 0:
        raise ValueError('No parent-backbone CA contacts within fixed 8 A cutoff')
    pair = (h.T @ weights @ a / weights.sum()).ravel()
    # Three sequence-position bins give a fixed dimension across H3 lengths.
    bins = np.minimum(np.arange(len(h3))*3//len(h3), 2)
    position = np.concatenate([h[bins == b].sum(0)/len(h3) for b in range(3)])
    comp = h.mean(0)
    return {'composition': comp, 'composition_position': np.r_[comp, position],
            'composition_contact': np.r_[comp, pair],
            'composition_position_contact': np.r_[comp, position, pair]}


def fit_fixed(x_train, y_train):
    x, y = np.asarray(x_train), np.asarray(y_train)
    if x.ndim != 2 or y.shape != (len(x),) or len(x) < 3:
        raise ValueError('Invalid training arrays')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite training data')
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0, solver='svd')).fit(x, y)
