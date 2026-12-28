"""Kernel functions and history weights (Section 4.3).
"""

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