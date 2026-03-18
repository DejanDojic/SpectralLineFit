import numpy as np
import sys
import os
from collections import Counter
from numpy.linalg import inv
from matplotlib import pyplot as plt
import csv
from numba import njit


from app.vendor.Routine.Chi_Square_Error_Routine import chi_square
from app.vendor.Routine.Gauss_elimination_Pivoting import gauss_elimin_pivot
from app.vendor.Routine.Fit_Routine.Marquardt_Levenberg_Routine import Marquardt_Levenberg
from app.vendor.Routine.Reading_Files_Three_Columns import import_data
from app.vendor.Routine.Fit_Routine.NonLinear_Algorith_PolyFit import Poly_Fit_Nonlinear

# @njit
def DLS_Fit_Routine(x_axis, y_axis, dy, k, remove_par, a_start, Gen_Fit_Function, Lambda, tol, iterations, weighting):

  max_d_array = []
  density_least_square_array = []

  counter_arr = []
  chi_square_arr = []

  indx_fix = np.array([], dtype=int)
  value_fix = np.array([])

  n = 0
  c = -1
  while True:
    if len(counter_arr) == 0 or counter_arr[c] != 0:
      Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting = Gen_Fit_Function(x_axis[n:], y_axis[n:], dy[n:]) # General Fit Function

      a, Delta_a, chi_square_value_new, reduced_chi_square, i = Marquardt_Levenberg(x_axis[n:], y_axis[n:], dy[n:], Fit_Function, 
                                                                                        a_start, Lambda, hess_matrix, chi_square, 
                                                                                        calc_coeff_correction, tol, iterations, weighting, indx_fix, value_fix)

      chi_square_value, residuals = chi_square(a, x_axis[n:], y_axis[n:], dy[n:], Fit_Function, indx_fix, value_fix)

      d = np.fabs(residuals)

      max_index_d = np.argmax(d)
    
    else:
      pass

    max_d = d[max_index_d]

    max_d_array.append(max_d)

    density_least_square_array.append(np.sum((d/dy[n:])**2) / (max_d/dy[max_index_d + n])**k)
    # It is crucial that we have max_index_d + n because now the size of dy is not changed.

    chi_square_arr.append(chi_square_value / (len(x_axis[n:]) - len(a)))
    c = c + 1
    counter = 0

    while True:
      pos = max_index_d + n

      x_axis[n], x_axis[pos] = x_axis[pos], x_axis[n]
      y_axis[n], y_axis[pos] = y_axis[pos], y_axis[n]
      dy[n], dy[pos]   = dy[pos], dy[n]

      n = n + 1 # It is very important to increase n at this place before performing the fit!

      Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting = Gen_Fit_Function(x_axis[n:], y_axis[n:], dy[n:]) # General Fit Function

      a, Delta_a, chi_square_value_new, reduced_chi_square, i = Marquardt_Levenberg(x_axis[n:], y_axis[n:], dy[n:], Fit_Function, 
                                                                                      a_start, Lambda, hess_matrix, chi_square, 
                                                                                      calc_coeff_correction, tol, iterations, weighting, indx_fix, value_fix)

      chi_square_value, residuals = chi_square(a, x_axis[n:], y_axis[n:], dy[n:], Fit_Function, indx_fix, value_fix)

      # chi_square_arr.append(chi_square_value / (len(x_axis[n:]) - len(a))/len(x_axis))

      d = np.fabs(residuals)

      max_index_d = np.argmax(d)
      max_d_new = d[max_index_d]

      if max_d_new > remove_par * max_d:
        counter = counter + 1

      else:
        break

    counter_arr.append(counter)

    if len(x_axis) <= len(a) + 2 + n:
      break

  max_DLS_index = np.argmax(density_least_square_array)
  sec_while_loop = int(np.sum(counter_arr[:max_DLS_index]))

  Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting = Gen_Fit_Function(x_axis[(max_DLS_index + sec_while_loop):], y_axis[(max_DLS_index + sec_while_loop):], dy[(max_DLS_index + sec_while_loop):])
  
  a_close, Delta_a_close, chi_square_value_new, reduced_chi_square, j = Marquardt_Levenberg(x_axis[(max_DLS_index + sec_while_loop):], y_axis[(max_DLS_index + sec_while_loop):], dy[(max_DLS_index + sec_while_loop):], Fit_Function, a_start, Lambda, hess_matrix, chi_square, 
                        calc_coeff_correction, tol, iterations, weighting, indx_fix, value_fix)

  return x_axis, y_axis, dy, max_d_array, density_least_square_array, max_DLS_index, sec_while_loop, \
    a_close, Delta_a_close, chi_square_value_new, reduced_chi_square


if __name__ == '__main__':
  
  poly_degree = 1
  remove_par = 0.9
  k = 2
  a_start = np.ones(poly_degree + 1, dtype=float)
  Lambda = 0.001
  tol = 1e-4
  iterations = 200

  file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Normally_Distributed_Points_Around_Straight_Line.txt'

  x_axis, y_axis, dy = import_data(file_path)

  if np.all(dy == 1.0):
     weighting = 0
  else: 
     weighting = 137

  Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting = Poly_Fit_Nonlinear(x_axis, y_axis, dy)

  x_axis1, y_axis1, dy1, max_d_array, density_least_square_array, max_DLS_index, sec_while_loop, \
    a_close, Delta_a_close, chi_square_value_new, reduced_chi_square = DLS_Fit_Routine(x_axis, y_axis, dy, k, remove_par, a_start, Poly_Fit_Nonlinear, Lambda, tol, iterations, weighting)
  
  x_draw_points = np.linspace(min(x_axis), max(x_axis), 500)
  y_draw_points = np.polyval(a_close[::-1], x_draw_points)

  plt.scatter(x_axis1[(max_DLS_index + sec_while_loop):], y_axis1[(max_DLS_index + sec_while_loop):], color='black', s=3**2)
  plt.scatter(x_axis1[:(max_DLS_index + sec_while_loop)], y_axis1[:(max_DLS_index + sec_while_loop)], edgecolors='blue', facecolor='none', linewidths=1)
  plt.plot(x_draw_points, y_draw_points, color='red')
  plt.show()



