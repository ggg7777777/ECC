"""Bayesian multinomial logistic regression (Laplace approximation) + calibration.

Model: P(y = k | x) = softmax(x·W)_k with the last class as reference
(its logit fixed to 0). Prior: W_j ~ N(0, 1/λ) for every non-intercept
weight (L2), which makes the MAP estimate well defined with correlated
features and shrinks redundant ones instead of counting them twice.

Posterior ≈ N(W_MAP, H⁻¹) where H is the Hessian of the negative log
posterior at the MAP (Laplace approximation):

    H_ab = Σ_i x_i x_iᵀ · p_ia (δ_ab − p_ib) + λ I δ_ab

Posterior draws propagate parameter uncertainty into probabilities and
expected value (Monte Carlo over parameters).

Calibration (fitted on a held-out, later slice of the training window):
    p_cal = softmax(z / T + b),  b_last = 0
T corrects over/under-confidence; the class offsets b correct the base rates
(temperature alone pulls probabilities toward uniform and inflates rare classes,
such as TP, which overstated EV in testing).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize
from scipy.special import log_softmax, softmax


@dataclass
class CalibrationReport:
    brier: float
    log_loss: float
    ece: float
    temperature: float
    n: int


class BayesianSoftmax:
    def __init__(self, n_classes: int = 3, l2: float = 1.0) -> None:
        self.K = n_classes
        self.l2 = l2
        self.W: np.ndarray | None = None
        self.cov: np.ndarray | None = None
        self.temperature = 1.0
        self.bias = np.zeros(n_classes)  # calibration offsets (last class fixed at 0)

    @staticmethod
    def _design(X: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(X)), X])

    def _logits(self, Xd: np.ndarray, W: np.ndarray) -> np.ndarray:
        z = Xd @ W
        return np.column_stack([z, np.zeros(len(Xd))]) if z.ndim == 2 else np.concatenate([z, np.zeros(z.shape[:-1] + (1,))], -1)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BayesianSoftmax":
        Xd = self._design(X)
        n, d = Xd.shape
        K1 = self.K - 1
        Y = np.eye(self.K)[y]
        mask = np.ones((d, K1))
        mask[0] = 0.0  # intercept not penalised

        def f(w: np.ndarray):
            W = w.reshape(d, K1)
            logits = self._logits(Xd, W)
            lp = log_softmax(logits, axis=1)
            P = np.exp(lp)
            nll = -np.sum(Y * lp) + 0.5 * self.l2 * np.sum(mask * W ** 2)
            grad = Xd.T @ (P[:, :K1] - Y[:, :K1]) + self.l2 * mask * W
            return nll, grad.ravel()

        res = optimize.minimize(f, np.zeros(d * K1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.W = res.x.reshape(d, K1)
        P = softmax(self._logits(Xd, self.W), axis=1)
        H = np.zeros((d * K1, d * K1))
        for a in range(K1):
            for b in range(K1):
                wts = P[:, a] * ((a == b) - P[:, b])
                H[a::K1, b::K1] = (Xd * wts[:, None]).T @ Xd
        H += np.diag((self.l2 * mask).ravel() + 1e-6)
        self.cov = np.linalg.inv(H)
        self.cov = 0.5 * (self.cov + self.cov.T)
        self._chol = np.linalg.cholesky(self.cov + 1e-12 * np.eye(len(self.cov)))
        return self

    def logits(self, X: np.ndarray) -> np.ndarray:
        return self._logits(self._design(X), self.W)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(self.logits(X) / self.temperature + self.bias, axis=1)

    def sample_proba(self, X: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        """Posterior predictive draws, shape (n_draws, n, K)."""
        d, K1 = self.W.shape
        L = self._chol
        draws = self.W.ravel()[None, :] + rng.standard_normal((n_draws, d * K1)) @ L.T
        Xd = self._design(X)
        z = np.einsum("nd,sdk->snk", Xd, draws.reshape(n_draws, d, K1))
        logits = np.concatenate([z, np.zeros(z.shape[:2] + (1,))], axis=2)
        return softmax(logits / self.temperature + self.bias, axis=2)

    def calibrate_temperature(self, X: np.ndarray, y: np.ndarray) -> float:
        """Fit temperature T and per-class offsets b on held-out data: p = softmax(z / T + b).

        Pure temperature scaling pulls probabilities towards uniform, which
        inflates rare classes (e.g. TP at 2R) when classes are imbalanced; the
        offsets restore the held-out class frequencies (vector-scaling lite).
        """
        logits = self.logits(X)
        K1 = self.K - 1
        idx = np.arange(len(y))

        def nll(theta: np.ndarray) -> float:
            T = np.exp(theta[0])
            b = np.concatenate([theta[1:], [0.0]])
            return -float(np.sum(log_softmax(logits / T + b, axis=1)[idx, y]))

        res = optimize.minimize(nll, np.zeros(1 + K1), method="L-BFGS-B",
                                bounds=[(np.log(0.5), np.log(10.0))] + [(-3.0, 3.0)] * K1)
        self.temperature = float(np.exp(res.x[0]))
        self.bias = np.concatenate([res.x[1:], [0.0]])
        return self.temperature


def calibration_report(P: np.ndarray, y: np.ndarray, temperature: float = 1.0, bins: int = 10) -> CalibrationReport:
    """Brier score, log loss and expected calibration error (top-class confidence)."""
    Y = np.eye(P.shape[1])[y]
    brier = float(np.mean(np.sum((P - Y) ** 2, axis=1)))
    ll = float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))))
    conf = P.max(axis=1)
    correct = (P.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return CalibrationReport(brier, ll, float(ece), temperature, len(y))
