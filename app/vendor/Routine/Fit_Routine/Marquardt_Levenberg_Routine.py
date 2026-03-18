import numpy as np
import sys
import os
from numpy.linalg import inv, solve
from numba import njit

from app.vendor.Routine.Chi_Square_Error_Routine import chi_square

# @njit
def Marquardt_Levenberg(x_axis, y_axis, dy, Fit_Function, a_start, Lambda, hess_matrix, chi_square, 
                        calc_coeff_correction, tol, iterations, weighting, indx_fix, value_fix):
  a_old = a_start
  Delta_a = np.zeros(len(a_start), dtype=float)

  for i in range(iterations):
    chi_square_value, residuals = chi_square(a_old, x_axis, y_axis, dy, Fit_Function, indx_fix, value_fix) # THIS IS ORIGINAL LINE OF CODE WHEN EVERYTHNG WORK!
    matrix, s = hess_matrix(a_old, Lambda, indx_fix, value_fix)
    delta_a = np.zeros(len(a_start), dtype=float)
    delta_a[~np.isin(np.arange(len(delta_a)), indx_fix)] = calc_coeff_correction(a_old, Lambda, indx_fix, value_fix) # everywhere excpet on the index_fix put the values that correspond to calc_coeff_correction(a_old, Lambda, indx_fix, value_fix)
    a_new = a_old + delta_a
    delta_a = np.delete(delta_a, indx_fix)
    chi_square_value_new, residuals = chi_square(a_new, x_axis, y_axis, dy, Fit_Function, indx_fix, value_fix)

    error = np.fabs(chi_square_value_new - chi_square_value) / (chi_square_value_new + 1e-12)
    # IMPORTANT: Delta_a DEPENDS ON THE CHOSEN TOLERANCE BECAUSE chi_square_value_new DEPENDS ON THE CHOSEN TOLERANCE. 
    # Delta_a ALSO DEPENDS ON THE NUMBER OF FITTING POINTS (N) BECAUSE IF THE FIT IS APPROPRIATE chi_square_value_new DOES NOT CHANGE TOO 
    # MUCH, i.e. GROWING SLOWER THAN 1/N.
    if error < tol:
      # print(f'The number of iterations is {i + 1}.')
      Lambda = 0
      matrix, s = hess_matrix(a_new, Lambda, indx_fix, value_fix)
      # covar = inv(matrix)
      covar = solve(matrix, np.eye(len(matrix))) # This is better then calculating the inverse matrix due to possibly ill conditions.
      diag_elemen_covar = covar.diagonal()
      reduced_chi_square = chi_square_value_new/(len(x_axis) - len(matrix))
      sigma_SB = np.sqrt(reduced_chi_square)
      if weighting == 0:
        Delta_a = sigma_SB * np.sqrt(diag_elemen_covar)
      else:
        Delta_a = np.sqrt(diag_elemen_covar)    
      
      return a_new, Delta_a, chi_square_value_new, reduced_chi_square, i

    if chi_square_value_new < chi_square_value: # Marquardt's contribution is updating the regularization term.
      Lambda = Lambda / 10
      a_old = a_new
      chi_square_value = chi_square_value_new
      
    else:
        Lambda = Lambda * 10

  raise RuntimeError(f'The algorithm did not converge after {iterations} iterations.')