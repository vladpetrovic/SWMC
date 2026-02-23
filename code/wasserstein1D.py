import numpy as np
import ot


def projected_wasserstein_1D_empirical(mu, nu, t, p):
    '''compute the projected Wassertein between two empirical measures evaluated on t
    mu: numpy array representing the first empirical measure
    nu: numpy array representing the second empirical measure
    t: numpy array of vectors on which to project
    p: exponent in the definition of the SW
    '''
    t = np.atleast_2d(t)
    mu_theta = mu.dot(t.T)
    nu_theta = nu.dot(t.T)
    mu_theta = np.sort(mu_theta.T, axis = 1)
    nu_theta = np.sort(nu_theta.T, axis = 1)
    z = abs((mu_theta-nu_theta) ** p)
    S = np.sum(z, axis = 1)
    S /= mu.shape[0]
    return S


def projected_wasserstein_1D_general(mu, nu, mu_weights, nu_weights, t, p):
    '''compute the projected Wassertein between two discrete measures evaluated on t
    mu: numpy array representing the first empirical measure
    nu: numpy array representing the second empirical measure
    mu_weights: array containing the weights for mu
    mu_weights: array containing the weights for nu
    t: numpy array of vectors on which to project
    p: exponent in the definition of the SW
    '''
    t = np.atleast_2d(t)
    mu_theta = mu.dot(t)
    nu_theta = nu.dot(t)
    return ot.lp.wasserstein_1d(mu_theta, nu_theta, mu_weights, nu_weights, p)