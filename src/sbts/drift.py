"""Drift estimation using the Nadaraya-Watson method."""

import numpy as np
from .kernels import log_history_weights


def _log_bridge_factor(data, times, i, t, x):

    y = data[:, i, :]
    end = times[i + 1]

    if i == 0:
        previous = np.zeros_like(y)
    else:
        previous = data[:, i - 1, :]

    term1 = np.sum((y - x)**2, axis=-1) / (2 * (end - t))
    term2 = np.sum((y - previous)**2, axis=-1) / (2 * (end - times[i]))

    return term2 - term1


def bridge_factor(data, times, i, t, x):

    return np.exp(_log_bridge_factor(data, times, i, t, x))


def bridge_probabilities(data, times, i, t, x, log_history):

    log_weights = _log_bridge_factor(data, times, i, t, x) + log_history
    max_log_weight = np.max(log_weights)

    if not np.isfinite(max_log_weight):
        raise ValueError(f"Invalid or zero bridge weights at observation {i + 1}")

    weights = np.exp(log_weights - max_log_weight)
    total = np.sum(weights)

    return weights / total


def estimate_drift(data, times, i, t, x, history, h, kernel, *, log_history=None):

    if log_history is None:
        log_history = log_history_weights(data, history, h, kernel)

    probabilities = bridge_probabilities(data, times, i, t, x, log_history)
    
    return (probabilities @ data[:, i, :] - x) / (times[i + 1] - t)
