"""Gaussian Hidden Markov Model (diagonal covariance), NumPy only.

Justification: gold returns show volatility clustering (calm vs turbulent
regimes, e.g. around FOMC/CPI). A 2-state HMM on [return, log range] gives a
probabilistic volatility state that does not depend on an arbitrary
percentile threshold.

* ``fit``: Baum-Welch (EM) in log space with variance floor.
* ``filter``: forward algorithm only — P(state_t | obs_0..t). No smoothing,
  so the output is causal and usable online.
States are sorted by variance of the first feature (state 0 = calm).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


class GaussianHMM:
    def __init__(self, n_states: int = 2, n_iter: int = 50, tol: float = 1e-4) -> None:
        self.k = n_states
        self.n_iter = n_iter
        self.tol = tol
        self.pi: np.ndarray | None = None
        self.A: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.var: np.ndarray | None = None
        self.loglik_: float = -np.inf

    @staticmethod
    def _as_2d(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        return X[:, None] if X.ndim == 1 else X

    def _log_emission(self, X: np.ndarray) -> np.ndarray:
        diff = X[:, None, :] - self.mu[None, :, :]
        return -0.5 * np.sum(np.log(2 * np.pi * self.var)[None] + diff ** 2 / self.var[None], axis=2)

    def fit(self, X: np.ndarray) -> "GaussianHMM":
        X = self._as_2d(X)
        T, _ = X.shape
        key = np.abs(X[:, 0] - X[:, 0].mean())  # initialise states by magnitude of the first feature
        edges = np.quantile(key, np.linspace(0, 1, self.k + 1)[1:-1])
        labels = np.searchsorted(edges, key)
        floor = 1e-6 * X.var(axis=0) + 1e-12
        self.mu = np.array([X[labels == s].mean(axis=0) if np.sum(labels == s) > 1 else X.mean(axis=0)
                            for s in range(self.k)])
        self.var = np.array([X[labels == s].var(axis=0) + floor if np.sum(labels == s) > 1 else X.var(axis=0) + floor
                             for s in range(self.k)])
        self.pi = np.full(self.k, 1.0 / self.k)
        self.A = np.full((self.k, self.k), 0.05 / max(self.k - 1, 1))
        np.fill_diagonal(self.A, 0.95)
        prev = -np.inf
        for _ in range(self.n_iter):
            logB = self._log_emission(X)
            logA = np.log(self.A)
            la = np.empty((T, self.k))
            la[0] = np.log(self.pi) + logB[0]
            for t in range(1, T):
                la[t] = logsumexp(la[t - 1][:, None] + logA, axis=0) + logB[t]
            lb = np.zeros((T, self.k))
            for t in range(T - 2, -1, -1):
                lb[t] = logsumexp(logA + (logB[t + 1] + lb[t + 1])[None, :], axis=1)
            ll = logsumexp(la[-1])
            gamma = np.exp(la + lb - ll)
            xi = np.exp(la[:-1, :, None] + logA[None] + (logB[1:] + lb[1:])[:, None, :] - ll)
            self.pi = np.clip(gamma[0], 1e-12, None)
            self.pi /= self.pi.sum()
            self.A = np.clip(xi.sum(axis=0), 1e-12, None)
            self.A /= self.A.sum(axis=1, keepdims=True)
            w = gamma.sum(axis=0) + 1e-12
            self.mu = (gamma.T @ X) / w[:, None]
            self.var = np.array([(gamma[:, s][:, None] * (X - self.mu[s]) ** 2).sum(axis=0) / w[s]
                                 for s in range(self.k)]) + floor
            self.loglik_ = float(ll)
            if abs(ll - prev) < self.tol * max(1.0, abs(prev)):
                break
            prev = ll
        order = np.argsort(self.var[:, 0])
        self.mu, self.var, self.pi = self.mu[order], self.var[order], self.pi[order]
        self.A = self.A[np.ix_(order, order)]
        return self

    def filter(self, X: np.ndarray) -> np.ndarray:
        """Forward-filtered state probabilities P(s_t | x_0..t), shape (T, k)."""
        X = self._as_2d(X)
        logB = self._log_emission(X)
        logA = np.log(self.A)
        out = np.empty((len(X), self.k))
        la = np.log(self.pi) + logB[0]
        la -= logsumexp(la)
        out[0] = np.exp(la)
        for t in range(1, len(X)):
            la = logsumexp(la[:, None] + logA, axis=0) + logB[t]
            la -= logsumexp(la)
            out[t] = np.exp(la)
        return out
