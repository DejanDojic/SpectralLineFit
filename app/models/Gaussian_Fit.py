import numpy as np
from matplotlib import pyplot as plt
import csv
from numba import njit
import time

from app.vendor.Routine.Chi_Square_Error_Routine import chi_square
from app.vendor.Routine.Gauss_elimination_Pivoting import gauss_elimin_pivot


def Gauss_Fit_Func(x_axis, y_axis, dy):

  def Fit_Function(a, x_axis, indx_fix, value_fix):
     a[indx_fix] = value_fix
     return a[0] + a[1] * np.exp((-4*np.log(2)*(x_axis-a[2])**2)/(a[3]**2)) # a[0] = base line, a[1] = height, a[2] = center, a[3] = FWHM
  

  def hess_matrix(a, Lambda, indx_fix, value_fix):
    chi_square_value, residuals = chi_square(a, x_axis, y_axis, dy, Fit_Function, indx_fix, value_fix)

    a_der_arr = []

    a0_der = np.ones(len(x_axis), dtype=float)
    a1_der = np.exp((-4*np.log(2)*(x_axis-a[2])**2)/(a[3]**2))
    a2_der = a[1] * a1_der * 8*np.log(2)*(x_axis - a[2]) / a[3]**2
    a3_der = a[1] * a1_der * 8*np.log(2)*(x_axis - a[2])**2 / a[3]**3

    a_der_arr = [a0_der, a1_der, a2_der, a3_der]

    s = np.zeros(len(a), dtype=float)
    
    matrix = np.zeros((len(a), len(a)), dtype=float)

    for i in range(len(a)):
      s[i] = np.sum((residuals*a_der_arr[i])/dy**2)
      for j in range(len(a)):
        if i <= j:
          matrix[i, j] = np.sum((a_der_arr[i] * a_der_arr[j])/dy**2) 
        else:
          matrix[i, j] = matrix[j, i]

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
    A, s = hess_matrix(a, Lambda, indx_fix, value_fix)
    
    # delta_a = gauss_jordan(A, s)
    delta_a = gauss_elimin_pivot(A, s)
    return delta_a


  weighting = 0 if np.allclose(dy, 1.0) else 137

  return Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting


if __name__ == "__main__":
    # IMPORTANT: run as module from project root:
    #   python -m app.models.Gaussian_Fit

    import csv
    from matplotlib import pyplot as plt

    from app.vendor.Routine.Reading_Files_Three_Columns import import_data
    from app.vendor.Routine.Romberg_Integration_Routine import romberg
    from app.vendor.Routine.Ridder_Differentiation_Routine import dfridr
    from app.vendor.Routine.Fit_Routine.Marquardt_Levenberg_Routine import Marquardt_Levenberg
    from app.vendor.Routine.Fit_Routine.DLS_Fit_Routine import DLS_Fit_Routine

    file_path = "C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\Gaussian\\Generated_Gauss_Distribution_NO_errors.txt"
    x_axis, y_axis, dy = import_data(file_path)

    Fit_Function, hess_matrix, chi_square_fn, calc_coeff_correction, weighting = Gauss_Fit_Func(x_axis, y_axis, dy)


    def OLS():
        base = 0.0
        height = np.max(y_axis) - base
        center = x_axis[np.argmax(y_axis)]
        half_height = (height + base) / 2

        indx = np.argmin(np.fabs(half_height - y_axis))
        fwhm = 2 * np.fabs(x_axis[indx] - center)

        a_start = np.array([base, height, center, fwhm], dtype=float)

        indx_fix, value_fix = np.array([], dtype=int), np.array([], dtype=a_start.dtype)
        a_start[indx_fix] = value_fix

        print(a_start)

        Lambda = 0.001
        tol = 1e-3
        iterations = 200

        a, Delta_a, chi_square_value, reduced_chi_square, iterations_done = Marquardt_Levenberg(
            x_axis, y_axis, dy,
            Fit_Function,
            a_start,
            Lambda,
            hess_matrix,
            chi_square_fn,
            calc_coeff_correction,
            tol,
            iterations,
            weighting,
            indx_fix,
            value_fix
        )

        stdev_y_axis = np.sum((y_axis - np.mean(y_axis)) ** 2)
        R_squared = 1 - chi_square_value / stdev_y_axis

        temp = np.zeros(len(a_start), dtype=a_start.dtype)
        temp[np.isin(np.arange(len(temp)), indx_fix)] = 0.0
        temp[~np.isin(np.arange(len(temp)), indx_fix)] = Delta_a
        Delta_a = temp

        def gauss(x, a):
          return a[0] + a[1] * np.exp((-4*np.log(2)*(x-a[2])**2)/(a[3]**2))
    
        def area_of_line(a):
          x_area = np.linspace(np.min(x_axis), np.max(x_axis), 8000)
          y_area = gauss(x_area, a)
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

        area_t = a[1]*a[3]*np.sqrt(np.pi/np.log(2))/2
        delta_area_t = area_t*np.sqrt((Delta_a[1]/a[1])**2 + (Delta_a[3]/a[3])**2)

        def smart_format(x, threshold=1e-4, sig=4):
          if abs(x) < threshold:
            return format(x, f".{sig}e")
          else:
            return format(x, f".{sig}g")

        def print_text():
            print(f"     Base line: {smart_format(a[0])} ± {smart_format(Delta_a[0])}")
            print(f"     Height:    {smart_format(a[1])} ± {smart_format(Delta_a[1])}")
            print(f"     Center:    {smart_format(a[2])} ± {smart_format(Delta_a[2])}")
            print(f"     FWHM:      {smart_format(a[3])} ± {smart_format(Delta_a[3])}")
            print(f'     Area: {area} ± {delta_A}')
            print(f'     Area_t: {area_t} ± {delta_area_t}')
            print("")
            print("   Statistics:")
            print(f"     N points:          {len(x_axis)}")
            print(f"     Chi-Square:        {smart_format(chi_square_value)}")
            print(f"     Reduced Chi-Square:{smart_format(reduced_chi_square)}")
            print(f"     Iterations:        {iterations_done}")
            print(f"     R^2:               {smart_format(R_squared)}")
            print("")

        def fit_drawing():
            x_draw = np.linspace(np.min(x_axis), np.max(x_axis), 500)
            y_draw = a[0] + a[1] * np.exp((-4 * np.log(2) * (x_draw - a[2]) ** 2) / (a[3] ** 2))

            fig = plt.figure(figsize=(12, 12), dpi=150)
            ax = fig.add_subplot(111)

            if weighting == 0:
                ax.scatter(x_axis, y_axis, s=9, c='black')
            else:
                ax.errorbar(x_axis, y_axis, yerr=dy, fmt="o", capsize=2, elinewidth=0.5, ms=4)

            ax.plot(x_draw, y_draw, color='red')
            plt.show()

        print(("GAUSSIAN NON-WEIGHTED FIT REPORT:" if weighting == 0 else "GAUSSIAN WEIGHTED FIT REPORT:"))
        print_text()
        fit_drawing()

        return a, Delta_a

    USE_DLS = False
    if USE_DLS:
        # ostavi tvoj DLS deo kako jeste, samo su importi već sređeni
        pass
    else:
        OLS()



