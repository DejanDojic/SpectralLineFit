import numpy as np
import sys
import os
import csv
from numpy.linalg import inv
from matplotlib import pyplot as plt
import inspect

from app.vendor.Routine.Chi_Square_Error_Routine import chi_square
from app.vendor.Routine.Gauss_elimination_Pivoting import gauss_elimin_pivot


def Poly_Fit_Nonlinear(x_axis, y_axis, dy):

  def Fit_Function(a, x_axis, indx_fix, value_fix):
    a = np.array(a, copy=True)
    a[indx_fix] = value_fix
    return np.polyval(a[::-1], x_axis)

  def hess_matrix(a, Lambda, indx_fix, value_fix):
    # x_axis, gauss, dy = import_data(file_path)
    chi_square_value_5, residuals = chi_square(a, x_axis, y_axis, dy, Fit_Function, indx_fix, value_fix)

    poly_degree = len(a) - 1

    a_derivative_arr = np.array([x_axis**i for i in range(0, poly_degree + 1)])

    s = np.zeros(poly_degree + 1, dtype=float)
    matrix = np.zeros((poly_degree + 1, poly_degree + 1), dtype=float) # len(a) = poly_degree + 1
     
    for j in range(poly_degree + 1):
      s[j] = np.sum((residuals * a_derivative_arr[j]) / dy**2)
      for k in range(poly_degree + 1):
          matrix[j, k] = np.sum((a_derivative_arr[j] * a_derivative_arr[k]) / dy**2)
          matrix[k, j] = matrix[j, k]

    matrix[np.diag_indices_from(matrix)] += Lambda

    #------------------------------------------------
    # This applies when parameters fixing is needed.
    # This part reduces the size of the matrix and vector s.
    mask = ~np.isin(np.arange(matrix.shape[0]), indx_fix)
    matrix = matrix[mask, :][:, mask]
    s = s[mask]
    #-----------------------------------------

    return matrix, s
  
  def calc_coeff_correction(a, Lambda, indx_fix, value_fix):
    sys.path.append(os.path.abspath('C:\\DD\\Numerical methods\\Kiusalaas and Gezerlis_Learning\\System of linear equations_Kiusalaas_Gezerlis'))
    # from Gauss_Jordan import gauss_jordan

    A, s = hess_matrix(a, Lambda, indx_fix, value_fix)
    
    # delta_a = gauss_jordan(A, s)
    delta_a = gauss_elimin_pivot(A, s)
    return delta_a
  
  weighting = 0 if np.allclose(dy, 1.0) else 137
  
  return Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting


if __name__ == '__main__':

  from app.vendor.Routine.Reading_Files_Three_Columns import import_data
  from app.vendor.Routine.Romberg_Integration_Routine import romberg
  from app.vendor.Routine.Ridder_Differentiation_Routine import dfridr
  from app.vendor.Routine.Fit_Routine.Marquardt_Levenberg_Routine import Marquardt_Levenberg
  from app.vendor.Routine.Fit_Routine.DLS_Fit_Routine import DLS_Fit_Routine
  
  file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Poly_Fit\\Data\\x_y_Data_non_weighted.txt'
  # file_path  = 'C:\\DD\\Numerical methods\\Fitovanje\\Normally_Distributed_Points_Around_Straight_Line.txt'

  # from Read_File_Routine.Reading_Files_Saved_as_FVB_from_SB_program import import_data
  # file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\DLS_Fit\\Bi_498nm.txt'

  x_axis, y_axis, dy = import_data(file_path)

  Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting = Poly_Fit_Nonlinear(x_axis, y_axis, dy)

  remove_par = 0.9
  k = 2
  Lambda = 0.001
  tol = 1e-4
  iterations = 200


  def OLS():

    poly_degree = 1

    a_start = np.ones(poly_degree + 1, dtype=float)

    indx_fix = np.array([], dtype=int)
    value_fix = np.array([], dtype=a_start.dtype)

    a_start[indx_fix] = value_fix

    global iterations

    a, Delta_a, chi_square_value, reduced_chi_square, iterations = Marquardt_Levenberg(x_axis, y_axis, dy, Fit_Function, a_start, Lambda, hess_matrix, chi_square, calc_coeff_correction, tol, iterations, weighting,  indx_fix, value_fix)

    temp = np.zeros(len(a_start), dtype=a_start.dtype)
    temp[np.isin(np.arange(len(temp)), indx_fix)] = 0.0
    temp[~np.isin(np.arange(len(temp)), indx_fix)] = Delta_a
    Delta_a = temp

    def print_text_OLS():
      for z in range(poly_degree + 1):
        print(f'a{z}: {a[z]} ± {Delta_a[z]}')

      print('')
      print(f'   Statistics:')
      print(f'     Number of fitting points: {len(x_axis)}')
      print(f'     Chi-Square: {chi_square_value}')
      print(f'     Reduced Chi-Square: {reduced_chi_square}')
      print('')

    def output_print(print_text_OLS):

      if weighting == 0:
        print('POLYNOMIAL NON-WEIGHTED NON-LINEAR FIT REPORT:')
        print_text_OLS()
      
      else:
        print('POLYNOMIAL WEIGHTED NON-LINEAR FIT REPORT:')
        print_text_OLS()
        

    def fit_drawing():
      x_draw_points = np.linspace(min(x_axis), max(x_axis), 500)
      y_draw_points = np.polyval(a[::-1], x_draw_points)

      fig = plt.figure(figsize=(12, 12), facecolor='lightgray', edgecolor='red', dpi=150)

      sub_plot1 = fig.add_subplot(111)

      if weighting == 0:
        sub_plot1.scatter(x_axis, y_axis, color='black', s=3**2)
      else:
        sub_plot1.errorbar(x_axis, y_axis, yerr=dy, fmt = 'o', label='Experimental points', 
                            capsize=2, elinewidth=0.5, ecolor='black', mfc='black', mec='black', ms=4, mew=0.5, zorder=1)
      sub_plot1.plot(x_draw_points, y_draw_points, color='red', zorder=2)

      sub_plot1.legend(loc='best', prop={'family': 'Times New Roman', 'weight': 'normal', 'style': 'italic', 'size': 8})
      sub_plot1.set_title('Gaussian', font='Times New Roman')
      sub_plot1.set_xlabel('$x$', font='Times New Roman', fontstyle='italic', fontsize=10, fontweight='light')
      sub_plot1.set_ylabel('y', font='Times New Roman', fontstyle='normal', fontsize=10, fontweight='light')

      plt.show()

    output_print(print_text_OLS)
    fit_drawing()
    






