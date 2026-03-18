import numpy as np
import sys
import os
from Ridder_Differentiation_Routine import dfridr
from Romberg_Integration_Routine import romberg
from numba import njit
from scipy.integrate import romb

sys.path.append(os.path.abspath("C:\\DD\\Numerical methods"))
import Clear_Terminal

def gauss(x, a1, a2, a3):
    return a1 * np.exp((-(x-a2)**2)/(2*a3**2))

# a = [1.0035992602384314, 1.003377094684833, 1.000394033926575]
a1, d_a1 = 1.0035992602384314, 0.0025926960302898277
a2, d_a2 = 1.003377094684833, 0.0027017074116991342
a3, d_a3 = 1.000394033926575, 0.0034753149994064658
a = a2 - 10 * a3
b = a2 + 10 * a3
# x=1

area = romberg(lambda x: gauss(x, a1, a2, a3), a=a, b=b)
# print(area)

delta_delta_a1 = dfridr(lambda a1: romberg(lambda x: gauss(x, a1, a2, a3), a=a, b=b), x=a1, h=0.1)
delta_delta_a2 = dfridr(lambda a2: romberg(lambda x: gauss(x, a1, a2, a3), a=a, b=b), x=a2, h=0.1)
delta_delta_a3 = dfridr(lambda a3: romberg(lambda x: gauss(x, a1, a2, a3), a=a, b=b), x=a3, h=0.1)

# print(f'der_a1: {delta_delta_a1} \n der_a2: {delta_delta_a2} \n der_a3: {delta_delta_a3}')

sigma_squared = delta_delta_a1 * delta_delta_a1 * d_a1 * d_a1 + delta_delta_a2 * delta_delta_a2 * d_a2 * d_a2 + delta_delta_a3 * delta_delta_a3 * d_a3 * d_a3

delta_area = np.sqrt(sigma_squared)

print(area, delta_area)





def f(x, y):
    return x**2*np.exp(-y)

y=3
value = dfridr(lambda y: romberg(lambda x: f(x, y), a=0, b=1), x=y, h=0.1)

print(value)




    
