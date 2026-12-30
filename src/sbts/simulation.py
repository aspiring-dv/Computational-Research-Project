"""SBTS trajectory generation and conditional prediction."""

import numpy as np
from .drift import bridge_probabilities, estimate_drift
from .kernels import log_history_weights

def simulate_path(data, times, h, kernel, n_substeps, rng, *, history=None):
    """Simulate an Euler path, optionally keeping a fixed observed prefix."""

    _, N, d = data.shape

    path = np.zeros((N, d))
    start = 0
    if history is not None:
        history = np.asarray(history)
        if history.ndim != 2 or history.shape[1] != d or len(history) > N:
            raise ValueError("history must have shape (i, d) with i <= N")
        start = len(history)
        path[:start] = history
    x = path[start - 1].copy() if start else np.zeros(d)

    for i in range(start, N):

        history = path[:i, :]
        log_history = log_history_weights(data, history, h, kernel)
        dt = (times[i+1] - times[i]) / n_substeps
        noise_scale = np.sqrt(dt)

        for k in range(n_substeps):

            t = times[i] + k * dt

            drift = estimate_drift(
                data, times, i, t, x, history, h, kernel, log_history=log_history
            )

            eps = rng.standard_normal(d)

            x += drift * dt + eps * noise_scale

        path[i, :] = x

    return path


def generate_paths(data, times, h, kernel, n_substeps, n_paths, rng, *, history=None):
    """Generate paths with the same observed prefix when one is supplied."""

    _, N, d = data.shape

    paths = np.zeros((n_paths, N, d))

    for m in range(n_paths):

        paths[m, :, :] = simulate_path(data, times, h, kernel, n_substeps, rng, history=history)

    return paths


def simulate_path_exact(data, times, h, kernel, rng):

    M, N, d = data.shape

    path = np.zeros((N, d))
    x = np.zeros(d)

    for i in range(N):

        history = path[:i, :]

        log_history = log_history_weights(data, history, h, kernel)
        probabilities = bridge_probabilities(data, times, i, times[i], x, log_history)

        m = rng.choice(M, p=probabilities)

        x = data[m, i, :]
        path[i, :] = x

    return path

def generate_paths_exact(data, times, h, kernel, n_paths, rng):

    M, N, d = data.shape

    paths = np.zeros((n_paths, N, d))

    for m in range(n_paths):
        paths[m, :, :] = simulate_path_exact(
            data, times, h, kernel, rng
        )

    return paths


def conditional_means_exact(data, times, h, kernel, histories):

    _, N, d = data.shape
    histories = np.asarray(histories)

    if histories.ndim != 3:
        raise ValueError("histories must have shape (n_histories, i, d)")

    n_histories, i, history_dim = histories.shape
    if i >= N or history_dim != d:
        raise ValueError("histories must match the data dimension and leave a next observation")

    means = np.zeros((n_histories, d))
    zero_count = 0
    x = np.zeros(d)

    for j, history in enumerate(histories):
        log_history = log_history_weights(data, history, h, kernel)
        if np.isneginf(log_history).all():
            zero_count += 1
            continue

        if i > 0:
            x = history[-1]

        weights = bridge_probabilities(data, times, i, times[i], x, log_history)
        means[j] = weights @ data[:, i]

    if zero_count > 0:
        return None, zero_count

    return means, 0
