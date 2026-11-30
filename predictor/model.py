"""NumPy inference for CoverSpec predictor exports."""

import numpy as np

BUDGETS = (0.02, 0.05, 0.10)
MAX_DRAFT = 16
HIDDEN_DIM = 256
VARIANTS = ("full", "no_coverage", "single_alpha", "prompt_only")


def features(hidden, budget, coverage, alpha, variant):
    """Build one feature row per cycle and candidate budget."""
    columns = [hidden, budget[:, None] * 10, alpha[:, None]]
    if variant != "no_coverage":
        columns.append(coverage[:, None])
    return np.concatenate(columns, axis=1, dtype=np.float32)


def sigmoid(logits):
    return np.exp(-np.logaddexp(0, -logits))


class Predictor:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as export:
            if export["version"].item() != 1:
                raise ValueError("Unsupported predictor export version")
            self.variant = str(export["variant"].item())
            self.weights = tuple(export[key] for key in ("w1", "b1", "w2", "b2"))

    def predict(self, hidden, coverage, alpha):
        """Return conditional probabilities shaped (..., 3 budgets, 16 positions).

        Hidden is (..., 256), coverage is (..., 3) in BUDGETS order, and
        alpha is one causal acceptance statistic per request. For prompt_only,
        pass cycle-zero inputs throughout the request.
        """
        hidden = np.asarray(hidden, dtype=np.float32)
        shape = hidden.shape[:-1]
        if hidden.shape[-1:] != (HIDDEN_DIM,):
            raise ValueError("Expected 256-dimensional hidden states")
        coverage = np.broadcast_to(coverage, (*shape, len(BUDGETS)))
        alpha = np.broadcast_to(alpha, shape)
        budgets = np.broadcast_to(BUDGETS, coverage.shape)
        x = features(np.repeat(hidden.reshape(-1, HIDDEN_DIM), len(BUDGETS), axis=0),
                     budgets.ravel(), coverage.ravel(),
                     np.repeat(alpha.ravel(), len(BUDGETS)), self.variant)
        w1, b1, w2, b2 = self.weights
        probability = sigmoid(np.maximum(x @ w1 + b1, 0) @ w2 + b2)
        return np.broadcast_to(probability, (len(x), MAX_DRAFT)).reshape(
            *shape, len(BUDGETS), MAX_DRAFT
        )
