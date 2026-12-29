"""Statistical metrics for evaluating generated time series."""

import numpy as np
from scipy.stats import ks_2samp


def marginal_statistics(data):

    mean = np.mean(data, axis=0)
    q05 = np.quantile(data, q=0.05, axis=0)
    q95 = np.quantile(data, q=0.95, axis=0)

    return mean, q05, q95


def ks_pvalues(reference, generated):

    return ks_2samp(reference, generated, axis=0).pvalue


def covariance_matrix(data):
    M = data.shape[0]
    flattened = data.reshape(M, -1)

    return np.cov(flattened, rowvar=False)


def correlation_matrix(data):
    M = data.shape[0]
    flattened = data.reshape(M, -1)

    return np.corrcoef(flattened, rowvar=False)
                    
                         
def quadratic_variation(data):

    increments = np.diff(data, axis=1, prepend=0)

    return np.sum(increments**2, axis=(1, 2))


def hurst_estimates(data):

    N = data.shape[1]
    Q = quadratic_variation(data)

    return 0.5 * (1 - np.log(Q) / np.log(N))