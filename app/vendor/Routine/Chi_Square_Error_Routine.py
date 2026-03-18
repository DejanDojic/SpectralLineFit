
import numpy as np
import sys
import os
import csv
from numpy.linalg import solve
from numba import njit

def chi_square(a, x_axis, y_axis, dy, Fit_Function, indx_fix, value_fix):
  residuals = y_axis - Fit_Function(a, x_axis, indx_fix, value_fix)
  chi_square_value = np.sum((residuals / dy) ** 2)
  return chi_square_value, residuals


# @njit
# def chi_square(a, x_axis, y_axis, dy, y_model):
#     residuals = (y_axis - y_model)
#     return np.sum((residuals / dy**2)), residuals

# def compute_chi_square(a, x_axis, y_axis, dy, Fit_Function):
#     y_model = Fit_Function(a, x_axis)  # Compute model values
#     return chi_square(a, x_axis, y_axis, dy, y_model)
