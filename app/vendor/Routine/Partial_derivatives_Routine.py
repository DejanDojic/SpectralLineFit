import numpy as np
import sys
import os
from Ridder_Differentiation_Routine import dfridr
from Romberg_Integration_Routine import romberg
from numba import njit

sys.path.append(os.path.abspath("C:\\DD\\Numerical methods"))
import Clear_Terminal

# @njit
def gauss(x, A, mu, sigma):
    return A * np.exp((-(x-mu)**2)/(2*sigma**2))

A = 1
mu = 1
sigma = 1
a = mu - 5 * sigma
b = mu + 5 * sigma
x=10

gauss_A = romberg(lambda A: gauss(x, A, mu, sigma), a=a, b=b)
print(gauss_A)



def f_int(f, a, b, *args):
    f_x = lambda x: f(x, *args)
    return romberg(f_x, a, b)































