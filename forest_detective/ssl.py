"""Self-supervised representation learning on unlabelled observations.

Pretext task (augmentation invariance, BYOL/denoising-autoencoder style): an MLP
learns to map the features of a *corrupted* view (gain change, time shift,
added noise floor, masking, blur, crop) back to the features of the clean view.
It never sees a species label. The bottleneck layer becomes an embedding in
which re-recordings of the same kind of sound sit close together even under
different noise, so it is used for clustering unknowns.

CPU-only (scikit-learn). If you have a GPU, swap in a SimCLR/BYOL encoder over
spectrograms or BioCLIP/BirdNET embeddings: the rest of the pipeline only needs
``transform(features) -> embeddings``.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class SelfSupervisedEncoder:
    def __init__(self, bottleneck: int = 16, hidden: int = 64, views: int = 3, seed: int = 0):
        self.bottleneck = bottleneck
        self.hidden = hidden
        self.views = views
        self.seed = seed
        self.loss_curve_: list[float] = []

    def fit(self, items: list, feature_fn, augment_fn, clean_features: np.ndarray | None = None) -> "SelfSupervisedEncoder":
        rng = np.random.default_rng(self.seed)
        clean = clean_features if clean_features is not None else np.stack([feature_fn(it) for it in items])
        Xa, Yc = [], []
        for it, c in zip(items, clean):
            Xa.append(c)
            Yc.append(c)
            for _ in range(self.views):
                Xa.append(feature_fn(augment_fn(it, rng)))
                Yc.append(c)
        Xa, Yc = np.asarray(Xa), np.asarray(Yc)
        self.scaler = StandardScaler().fit(np.vstack([Xa, clean]))
        # Centered tanh bottleneck distributes representations across [-1, 1]^d instead of positive orthant R_+^d
        self.mlp = MLPRegressor(hidden_layer_sizes=(self.hidden, self.bottleneck, self.hidden), activation="tanh",
                                alpha=1e-3, learning_rate_init=2e-3, max_iter=400, early_stopping=True,
                                random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.mlp.fit(self.scaler.transform(Xa), self.scaler.transform(Yc))
        self.loss_curve_ = list(map(float, self.mlp.loss_curve_))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        h = self.scaler.transform(np.atleast_2d(X))
        for W, b in zip(self.mlp.coefs_[:2], self.mlp.intercepts_[:2]):
            h = np.tanh(h @ W + b)
        n = np.linalg.norm(h, axis=1, keepdims=True)
        return h / (n + 1e-8)
