import numpy as np
from numba import njit
from matplotlib import pyplot as plt
import sys
import os

sys.path.append(os.path.abspath("C:\\DD\\Numerical methods"))
import Clear_Terminal


class GaussianQudrature:

    @staticmethod
    def gauss_hermite(f, n): # weight function is e^(-x**2), x=-infty, +infty.
        xi, wi = np.polynomial.hermite.hermgauss(n)

        return np.sum(wi*f(xi))
    

    @staticmethod
    def gauss_legendre(f, a, b, n): # weight function is 1, x=a, b.
        xi, wi = np.polynomial.legendre.leggauss(n)

        x_mapped = 0.5 * (b - a) * xi + 0.5 * (b + a)
        w_mapped = 0.5 * (b - a) * wi

        return np.sum(w_mapped*f(x_mapped))
    

    @staticmethod
    def gauss_laguere(f, n): # weight function is x**(alpha)e^(-x) x=0, +infty.
        xi, wi = np.polynomial.laguerre.laggauss(n)

        return np.sum(wi*f(xi))
    

    @staticmethod
    def gauss_chebyshev(f, n): # weight function is 1/sqrt(1-x**2), x=-1, 1
        xi, wi, = np.polynomial.chebyshev.chebgauss(n)

        return np.sum(wi*f(xi))



if __name__ == '__main__':

    f = lambda x: x**2

    integral_cheb = GaussianQudrature.gauss_chebyshev(f, n=10)

    print(integral_cheb)
