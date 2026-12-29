"""Synthetic time series models used in numerical experiments."""

import numpy as np


def nonlinear_ar(n_paths, b, beta_1, beta_2, sigma_1, sigma_2, sigma_3, rng):

    data = np.zeros((n_paths, 3, 1))

    eps_1 = sigma_1 * rng.standard_normal(n_paths)
    eps_2 = sigma_2 * rng.standard_normal(n_paths)
    eps_3 = sigma_3 * rng.standard_normal(n_paths)

    data[:, 0, 0] = b + eps_1
    data[:, 1, 0] = beta_1 * data[:, 0, 0] + eps_2
    data[:, 2, 0] = beta_2 * data[:, 1, 0] + np.sqrt(np.abs(data[:, 0, 0])) + eps_3

    return data
    


def multivariate_ar(n_paths, n_steps, d, phi, sigma, rng):
    
    data = np.zeros((n_paths, n_steps, d))

    Sigma = sigma * np.ones((d, d)) + (1 - sigma) * np.eye(d)

    eps = rng.multivariate_normal(mean=np.zeros(d),cov=Sigma,size=(n_paths, n_steps))

    data[:,0,:] = eps[:,0,:]

    for i in range(1,n_steps) : 

        data[:,i,:] = phi * data[:,i-1,:] + eps[:,i,:]

    return data




def garch(n_paths, n_steps, alpha0, alpha1, alpha2, noise_var, rng):

    data = np.zeros((n_paths, n_steps, 1))
    Sigma = np.zeros((n_paths, n_steps, 1))

    eps = np.sqrt(noise_var) * rng.standard_normal((n_paths, n_steps, 1))

    Sigma[:,0,:] = np.sqrt(alpha0)
    data[:,0,:] = Sigma[:,0,:] * eps[:,0,:]

    Sigma[:,1,:] = np.sqrt(alpha0 + alpha1 * data[:,0,:]**2)
    data[:,1,:] = Sigma[:,1,:] * eps[:,1,:]
    
    for i in range(2,n_steps) : 

        Sigma[:,i,:] = np.sqrt(alpha0 + alpha1 * data[:,i-1,:]**2 + alpha2 * data[:,i-2,:]**2)

        data[:,i,:] = Sigma[:,i,:] * eps[:,i,:]

    return data


def fractional_brownian(n_paths, times, hurst, rng):

    times = times[1:]
    N = len(times)
    H = hurst

    Sigma = np.array([[0.5 * (times[i]**(2*H) + times[j]**(2*H) - abs(times[j] - times[i])**(2*H)) for j in range(N)] for i in range(N)])

    return rng.multivariate_normal(mean=np.zeros(N), cov=Sigma, size=n_paths)[:, :, None]