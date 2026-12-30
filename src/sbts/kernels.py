"""Kernel functions and history weights."""

import numpy as np 

def gaussian_kernel(z):

    return np.exp(-np.sum(z**2, axis=-1)/2)

def quartic_kernel(z):

    norm_sq = np.sum(z**2, axis=-1)

    return np.where( norm_sq<=1 , (1-norm_sq)*(1-norm_sq) , 0 )    

def history_weights(data, history, h, kernel):

    i = history.shape[0]

    w = kernel( ( history - data[:,:i,:] ) / h)

    return np.prod(w,axis=1)


def log_history_weights(data, history, h, kernel):

    z = (history - data[:, :len(history), :]) / h

    if kernel is gaussian_kernel:
        return -0.5 * np.sum(z**2, axis=(1, 2))

    w = kernel(z)
    if (w < 0).any() or not np.isfinite(w).all():
        raise ValueError("Invalid kernel weights")

    log_w = np.full(w.shape, -np.inf)
    positive = w > 0
    log_w[positive] = np.log(w[positive])

    return np.sum(log_w, axis=1)
