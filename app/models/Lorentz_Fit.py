import numpy as np

from app.vendor.Routine.Chi_Square_Error_Routine import chi_square
from app.vendor.Routine.Gauss_elimination_Pivoting import gauss_elimin_pivot


def Lorentz_Fit_Func(x_axis, y_axis, dy):
  # a = [base, height, center, FWHM]

  def Fit_Function(a, x_axis, indx_fix, value_fix):
      a[indx_fix] = value_fix
      return a[0] + a[1] / (1.0 + (2.0 * (x_axis - a[2]) / a[3])**2)

  def hess_matrix(a, Lambda, indx_fix, value_fix):
      chi_square_value, residuals = chi_square(a, x_axis, y_axis, dy, Fit_Function, indx_fix, value_fix)

      u = 2.0 * (x_axis - a[2]) / a[3]
      denom = 1.0 + u*u
      denom2 = denom*denom

      a0_der = np.ones(len(x_axis), dtype=float)
      a1_der = 1.0 / denom
      a2_der = a[1] * (8.0 * (x_axis - a[2]) / (a[3]**2)) / denom2
      a3_der = a[1] * (8.0 * (x_axis - a[2])**2 / (a[3]**3)) / denom2

      a_der_arr = [a0_der, a1_der, a2_der, a3_der]

      s = np.zeros(len(a), dtype=float)
      matrix = np.zeros((len(a), len(a)), dtype=float)

      for i in range(len(a)):
          s[i] = np.sum((residuals * a_der_arr[i]) / dy**2)
          for j in range(len(a)):
              if i <= j:
                  matrix[i, j] = np.sum((a_der_arr[i] * a_der_arr[j]) / dy**2)
              else:
                  matrix[i, j] = matrix[j, i]

      matrix[np.diag_indices_from(matrix)] += Lambda

      # fixed-parameter reduction
      mask = ~np.isin(np.arange(matrix.shape[0]), indx_fix)
      matrix = matrix[mask, :][:, mask]
      s = s[mask]

      return matrix, s

  def calc_coeff_correction(a, Lambda, indx_fix, value_fix):
      A, s = hess_matrix(a, Lambda, indx_fix, value_fix)
      return gauss_elimin_pivot(A, s)

  weighting = 0 if np.allclose(dy, 1.0) else 137

  return Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting


if __name__ == '__main__':
  import csv
  from matplotlib import pyplot as plt

  from app.vendor.Routine.Reading_Files_Three_Columns import import_data
  from app.vendor.Routine.Romberg_Integration_Routine import romberg
  from app.vendor.Routine.Ridder_Differentiation_Routine import dfridr
  from app.vendor.Routine.Fit_Routine.Marquardt_Levenberg_Routine import Marquardt_Levenberg
  from app.vendor.Routine.Fit_Routine.DLS_Fit_Routine import DLS_Fit_Routine
  # NeI_asymm = np.genfromtxt('C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\j profile\\digitized_data_from_Milosavljevic2001_NeI_640nm.csv', dtype=float, delimiter=',')
  file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\Lorentzian\\Generated_Lorentz_Distribution_NO_errors.txt'
  # file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\Lorentzian\\Generated_Lorentz_Distribution_WITH_errors.txt'
  x_axis, y_axis, dy = import_data(file_path)

  # x_axis, y_axis, dy = NeI_asymm[:, 0], NeI_asymm[:, 1], np.ones(len(NeI_asymm)) 

  base = 0.0
  height = np.max(y_axis) - base
  center = x_axis[np.argmax(y_axis)]
  half_height = (height + base)/2

  indx = np.argmin(np.fabs(half_height - y_axis))

  fwhm = 2*np.fabs(x_axis[indx] - center)

  a_start = np.array([base, height, center, fwhm], dtype=float)
  indx_fix, value_fix = np.array([], dtype=int), np.array([], dtype=a_start.dtype)

  a_start[indx_fix] = value_fix

  print(a_start)

  Lambda = 0.001
  tol = 1e-3
  iterations = 200

  Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting = Lorentz_Fit_Func(x_axis, y_axis, dy)


  def lorentz(x, a1, a2, a3):
    return  a1/(1 + ((x-a2)/a3)**2)

  def OLS(a_start, Lambda, tol, iterations):
    
    a, Delta_a, chi_square_value, reduced_chi_square, iterations = Marquardt_Levenberg(x_axis, y_axis, dy, Fit_Function, a_start, Lambda, hess_matrix, chi_square, calc_coeff_correction, tol, iterations, weighting, indx_fix, value_fix)
    
    stdev_y_axis = np.sum((y_axis - np.mean(y_axis)) ** 2)
    R_squared = 1 - chi_square_value / stdev_y_axis

    temp = np.zeros(len(a_start), dtype=a_start.dtype)
    temp[np.isin(np.arange(len(temp)), indx_fix)] = 0.0
    temp[~np.isin(np.arange(len(temp)), indx_fix)] = Delta_a
    Delta_a = temp


    def lorentz(x, a):
      return  a[0] + a[1]/(1 + (2*(x-a[2])/a[3])**2)
    
    def area_of_line(a):
      x_area = np.linspace(np.min(x_axis), np.max(x_axis), 8000)
      y_area = lorentz(x_area, a)
      return np.trapezoid(y_area - a[0], x_area)
    
    def replace(a, i, val):
              b = a.copy()
              b[i] = val
              return b
    
    fixed = set(indx_fix.tolist())
    dA = np.zeros_like(a)
    for i in range(1, 4):
        if i in fixed:
            continue
        else:
            hi = 0.01*max(1.0, abs(a[i]))   # good “default” step
            dA[i] = dfridr(lambda t: area_of_line(replace(a, i, t)),
                        x=a[i], h=hi)

    sigma_A_sq = 0.0
    for i in range(1, 4):
        if i in fixed:
            continue
        else:
            sigma_A_sq += (dA[i]**2) * (Delta_a[i]**2)

    area = area_of_line(a)
    delta_A = np.sqrt(sigma_A_sq)

    area_t = a[1]*a[3]*np.pi/2
    delta_area_t = area_t*np.sqrt((Delta_a[1]/a[1])**2 + (Delta_a[3]/a[3])**2)

    def print_text_OLS():
      print(f'     Base line: {a[0]} ± {Delta_a[0]}')
      print(f'     Height: {a[1]} ± {Delta_a[1]} ')
      print(f'     Center: {a[2]} ± {Delta_a[2]} ')
      print(f'     FWHM: {a[3]} ± {Delta_a[3]} ')
      print(f'     Area: {area} ± {delta_A}')
      print(f'     Area_t: {area_t} ± {delta_area_t}')
      print('')
      print(f'   Statistics:')
      print(f'     Number of fitting points: {len(x_axis)}')
      print(f'     Chi-Square: {chi_square_value}')
      print(f'     Number of iterations: {iterations}')
      print(f'     Reduced Chi-Square: {reduced_chi_square}')
      print('')

    def output_print(print_text_OLS):

      if weighting == 0:
        print('LORENTZIAN NON-WEIGHTED FIT REPORT:')
        print_text_OLS()
      
      else:
        print('LORENTZIAN WEIGHTED FIT REPORT:')
        print_text_OLS()

    def fit_drawing():
      x_draw_points = np.linspace(min(x_axis), max(x_axis), 500)
      y_draw_points = a[0] + a[1] / (1.0 + (2.0 * (x_draw_points - a[2]) / a[3])**2)

      fig = plt.figure(figsize=(12, 12), facecolor='lightgray', edgecolor='red', dpi=150)

      sub_plot1 = fig.add_subplot(111)

      if weighting == 0:
        sub_plot1.scatter(x_axis, y_axis, color='black', s=3**2)
      else:
        sub_plot1.errorbar(x_axis, y_axis, yerr=dy, fmt = 'o', label='Experimental points', 
                            capsize=2, elinewidth=0.5, ecolor='black', mfc='black', mec='black', ms=4, mew=0.5, zorder=1)
      sub_plot1.plot(x_draw_points, y_draw_points, color='red', zorder=2)

      # sub_plot1.legend(loc='best', prop={'family': 'Times New Roman', 'weight': 'normal', 'style': 'italic', 'size': 8})
      sub_plot1.set_title('Gaussian', font='Times New Roman')
      sub_plot1.set_xlabel('$x$', font='Times New Roman', fontstyle='italic', fontsize=10, fontweight='light')
      sub_plot1.set_ylabel('y', font='Times New Roman', fontstyle='normal', fontsize=10, fontweight='light')

      plt.show()

    output_print(print_text_OLS)
    fit_drawing()

    return a, Delta_a

  def DLS_Fit():
    pass

  Use_DLS = False

  if Use_DLS:
    DLS_Fit()

  else:
    OLS(a_start, Lambda, tol, iterations)
