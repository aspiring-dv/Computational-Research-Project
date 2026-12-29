"""Trajectory generation using the Euler-Maruyama scheme."""

import numpy as np
from .drift import estimate_drift
from .drift import bridge_factor
from .kernels import history_weights

def simulate_path(data, times, h, kernel, n_substeps, rng):

    M, N, d = data.shape

    path = np.zeros((N, d))
    x = np.zeros(d)

    for i in range(N):

        history = path[:i,:]
        dt = (times[i+1] - times[i]) / n_substeps

        for k in range(n_substeps):

            t = times[i] + k * dt

            drift = estimate_drift(data=data,times=times,i=i,t=t,x=x,history=history,h=h,kernel=kernel)

            eps = rng.standard_normal(d)

            x += drift * dt + eps * np.sqrt(dt)

        path[i, :] = x

    return path


def generate_paths(data, times, h, kernel, n_substeps, n_paths, rng):

    M, N, d = data.shape

    paths = np.zeros((n_paths, N, d))

    for m in range(n_paths):

        paths[m,:,:] = simulate_path(data=data,times=times,h=h,kernel=kernel,n_substeps=n_substeps,rng=rng)

    return paths


def simulate_path_exact(data, times, h, kernel, rng):

    M, N, d = data.shape

    path = np.zeros((N, d))
    x = np.zeros(d)

    for i in range(N):

        history = path[:i, :]

        w = (
            bridge_factor(data, times, i, times[i], x)
            * history_weights(data, history, h, kernel)
        )

        total = np.sum(w)

        if total <= 0 or not np.isfinite(total):
            raise ValueError("Invalid sampling weights")

        probabilities = w / total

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
