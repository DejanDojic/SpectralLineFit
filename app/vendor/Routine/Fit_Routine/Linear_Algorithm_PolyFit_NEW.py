import numpy as np
import sys
import os
from numpy.linalg import solve, inv, det
from matplotlib import pyplot as plt


from app.vendor.Routine.Gauss_elimination_Pivoting import gauss_elimin_pivot


def Poly_Fit_Linear(x_axis, y_axis, dy):

  def Fit_Function(a, x_axis):
    poly_fit = np.polyval(a[::-1], x_axis)
    return poly_fit
  
  def matrix_linear(poly_degree):
    s = np.zeros(poly_degree + 1, dtype=float)

    matrix = np.zeros((poly_degree + 1, poly_degree + 1), dtype=float)

    for i in range(poly_degree + 1):
      s[i] = np.sum(((x_axis**i) * y_axis) / (dy)**2)
      for j in range(poly_degree + 1):
        if i == j:
          matrix[i][j] = np.sum(x_axis**(2*j) / (dy**2))
        else:
          matrix[i][j] = np.sum(x_axis**(i+j) / (dy)**2)          


    return matrix, s
  
  def calc_poly_coeff(poly_degree):

    A, s = matrix_linear(poly_degree)
    
    # delta_a = gauss_jordan(A, s)
    a = gauss_elimin_pivot(A, s)
    return a
  
  
  def errors(a, poly_degree):

    matrix, s = matrix_linear(poly_degree)
    covar = solve(matrix, np.eye(len(matrix)))

    residuals = y_axis - Fit_Function(a, x_axis)
    chi_square_value = np.sum((residuals / dy)**2)
    reduced_chi_square = chi_square_value / (len(x_axis) - len(matrix))

    sigma = np.sqrt(reduced_chi_square)
    
    diag_element_covar = covar.diagonal()

    if weighting == 0:
        Delta_a = sigma * np.sqrt(diag_element_covar)
    
    else:
        Delta_a = np.sqrt(diag_element_covar)

    return chi_square_value, reduced_chi_square, Delta_a
  
  weighting = None

  if np.all(dy == 1.0):
    weighting = 0
  else: 
    weighting != 0

  def print_text_OLS(a, Delta_a, chi_square_value, reduced_chi_square):
    for k in range(len(a)):
      print(f'a{k}: {format(a[k], '.3e')} ± {format(Delta_a[k], '.3e')}')
    print('')
    print(f'   Statistics:')
    print(f'     Number of fitting points: {len(x_axis)}')
    print(f'     Chi-Square: {chi_square_value}')
    print(f'     Reduced Chi-Square: {reduced_chi_square}')
    print('')

  def output_print(a, Delta_a, chi_square_value, reduced_chi_square):

    if weighting == 0:
      print('POLYNOMIAL NON-WEIGHTED LINEAR FIT REPORT:')
      print_text_OLS(a, Delta_a, chi_square_value, reduced_chi_square)
    
    else:
      print('POLYNOMIAL WEIGHTED LINEAR FIT REPORT:')
      print_text_OLS(a, Delta_a, chi_square_value, reduced_chi_square)

  
  def fit_drawing(a, num_points):
    x_draw_points = np.linspace(np.min(x_axis), np.max(x_axis), num_points)
    y_draw_points = np.polyval(a[::-1], x_draw_points)
        

    fig = plt.figure(figsize=(12, 12), facecolor='lightgray', edgecolor='red', dpi=150)

    sub_plot1 = fig.add_subplot(111)

    if weighting == 0:
      sub_plot1.scatter(x_axis, y_axis, color='black', s=4**2)
    else:
        sub_plot1.errorbar(x_axis, y_axis, yerr=dy, fmt = 'o', label='Experimental points', 
                          capsize=2, elinewidth=0.5, ecolor='black', mfc='black', mec='black', ms=4, mew=0.5, zorder=1)
    sub_plot1.plot(x_draw_points, y_draw_points, color='red', zorder=2)

    sub_plot1.legend(loc='best', prop={'family': 'Times New Roman', 'weight': 'normal', 'style': 'italic', 'size': 8})
    sub_plot1.set_title('PolyFit - Linear Algorithm', font='Times New Roman')
    sub_plot1.set_xlabel('$x$', font='Times New Roman', fontstyle='italic', fontsize=10, fontweight='light')
    sub_plot1.set_ylabel('y', font='Times New Roman', fontstyle='normal', fontsize=10, fontweight='light')

    plt.show()

  return Fit_Function, matrix_linear, calc_poly_coeff, errors, print_text_OLS, output_print, fit_drawing, weighting

if __name__=='__main__':

  from app.vendor.Routine.Reading_Files_Three_Columns import import_data

  file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Poly_Fit\\Data\\x_y_Data_non_weighted.txt'

  x_axis, y_axis, dy = import_data(file_path)
  poly_degree = 1 # HERE IS THE POLYNOMIAL DEGREE

  Fit_Function, matrix_linear, calc_poly_coeff, errors, print_text_OLS, output_print, fit_drawing, weighting = Poly_Fit_Linear(x_axis, y_axis, dy)

  matrix, s = matrix_linear(poly_degree)

  # matrix, s = matrix_linear(poly_degree)
  a = calc_poly_coeff(poly_degree)
  # poly_fit = Fit_Function(a, x_axis)

  chi_square_value, reduced_chi_square, Delta_a = errors(a, poly_degree)
  output_print(a, Delta_a, chi_square_value, reduced_chi_square)

  fit_drawing(a, num_points=500)

  # print(poly_fit)
  # print(matrix)
  # # print(inv(matrix))
  # print(det(matrix))