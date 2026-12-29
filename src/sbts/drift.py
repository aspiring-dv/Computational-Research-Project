"""Drift estimation using the Nadaraya-Watson method."""

import numpy as np
from .kernels import history_weights

def bridge_factor(data, times, i, t, x):

    y = data[:, i, :]

    if i == 0:
        previous = np.zeros_like(y)
    else:
        previous = data[:, i-1, :]

    term1 = np.sum((y - x)**2, axis=-1) / (2 * (times[i+1] - t))

    term2 = np.sum((y - previous)**2, axis=-1) / (2 * (times[i+1] - times[i]))

    return np.exp(-term1 + term2)

def estimate_drift(data, times, i, t, x, history, h, kernel):

    w = bridge_factor(data=data,times=times,i=i,t=t,x=x) * history_weights(data=data,history=history,h=h,kernel=kernel)

    return (np.sum(w[:,None] * data[:,i,:],axis=0)/np.sum(w)-x) / (times[i+1] - t)