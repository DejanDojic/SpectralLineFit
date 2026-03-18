import numpy as np
import sys
import os
from matplotlib import pyplot as plt
import csv
from numba import njit
import time
from scipy.special import wofz
from scipy.integrate import quad


from app.vendor.Routine.Chi_Square_Error_Routine import chi_square
from app.vendor.Routine.Gauss_elimination_Pivoting import gauss_elimin_pivot

import time

start = time.time()
def Voigt_Fit_Func(x_axis, y_axis, dy):
    

    def Fit_Function(a, x_axis, indx_fix, value_fix):
        
        # a = np.array(a, copy=True)
        a[indx_fix] = value_fix

        z = np.sqrt(np.log(2)) / a[4] * (2 * (x_axis - a[2]) + 1j * a[3])
        z_norm = (np.sqrt(np.log(2)) / a[4]) * 1j * a[3]

        return a[0] + (a[1]/np.real(wofz(z_norm))) * np.real(wofz(z))
    
    def hess_matrix(a, Lambda, indx_fix, value_fix):
        chi_square_value, residuals = chi_square(a, x_axis, y_axis, dy, Fit_Function, indx_fix, value_fix)

        z = np.sqrt(np.log(2)) / a[4] * (2 * (x_axis - a[2]) + 1j * a[3])
        z_norm = (np.sqrt(np.log(2)) / a[4]) * 1j * a[3]

        w_z = wofz(z)
        w_z_norm = wofz(z_norm)

        w_z_der = 1j*2/np.sqrt(np.pi) - 2*z*w_z
        w_z_norm_der = 1j*2/np.sqrt(np.pi) -2*z_norm*w_z_norm

        a0_der = np.ones(len(x_axis), dtype=float)

        a1_der = np.real(w_z) / np.real(w_z_norm) # with norm

        a2_der = - 2*np.sqrt(np.log(2))*a[1]/(a[4]) * (np.real(w_z_der) / np.real(w_z_norm)) # with norm

        a3_der = np.sqrt(np.log(2))* a[1]/(a[4]) * (np.real(1j*w_z_der) * np.real(w_z_norm) - np.real(w_z) * np.real(1j*w_z_norm_der))/(np.real(w_z_norm))**2

        a4_der = - a[1]/a[4] * (np.real(z*w_z_der)*np.real(w_z_norm) - np.real(w_z) * np.real(z_norm*w_z_norm_der)) / (np.real(w_z_norm))**2

        a_der_arr = [a0_der, a1_der, a2_der, a3_der, a4_der]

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
        matrix, s = hess_matrix(a, Lambda, indx_fix, value_fix)
        
        # delta_a = gauss_jordan(A, s)
        delta_a = gauss_elimin_pivot(matrix, s)
        return delta_a

    weighting = 0 if np.allclose(dy, 1.0) else 137

    return Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting


if __name__=="__main__":

    from app.vendor.Routine.Reading_Files_Three_Columns import import_data
    from app.vendor.Routine.Romberg_Integration_Routine import romberg
    from app.vendor.Routine.Ridder_Differentiation_Routine import dfridr
    from app.vendor.Routine.Fit_Routine.Marquardt_Levenberg_Routine import Marquardt_Levenberg
    from app.vendor.Routine.Fit_Routine.DLS_Fit_Routine import DLS_Fit_Routine

    file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\Voigt\\Generated_Voigt_Distribution_NO_errors.txt'
    # file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\j profile advanced\\Generated_K_profile_advanced.txt'
    # file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\j profile\\Generated_K_profile.txt'
    # file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\j profile\\Generated_K_profile_wg_greater_than_wl.txt'
    

    x_axis, y_axis, dy = import_data(file_path)
    # DeAbel_GeII = np.genfromtxt('C:\\DD\\SpectralLineFit\\app\\Data\\GeII_589nm_DeAbel_sirina5_poz10.txt', dtype=float, delimiter='      ')
    # DeAbel_He_Bi = np.genfromtxt('C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\j profile\\DeAbelProfileHe_Bi_5_15.txt', dtype=float, delimiter='      ')
    # DeAbel_Al = np.genfromtxt('C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\Voigt\\DeAbelProfile_Al_282nm_5_20.txt', dtype=float, delimiter='      ')
    # DeAbel_H_beta = np.genfromtxt('C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\j profile\\DeAbelProfileAl_H_beta_5_20.txt', dtype=float, delimiter='      ')
    # DeAbel_H_beta_red = np.genfromtxt('C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\j profile\\DeAbelProfileAl_H_beta_5_20_reduced.txt', dtype=float, delimiter='      ')
    # ArI_asymm = np.genfromtxt('C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\j profile\\digitized_data_from_Hahn1990_ArI_asymmetric line.csv', dtype=float, delimiter=',')
    # NeI_asymm = np.genfromtxt('C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\j profile\\digitized_data_from_Milosavljevic2001_NeI_640nm.csv', dtype=float, delimiter=',')
    
    # x_axis, y_axis, dy = DeAbel_GeII[:, 0], DeAbel_GeII[:, 1], np.ones(len(DeAbel_GeII))
    # x_axis, y_axis, dy = DeAbel_He_Bi[:, 0], DeAbel_He_Bi[:, 1], np.ones(len(DeAbel_He_Bi)) 
    # x_axis, y_axis, dy = DeAbel_Al[:, 0], DeAbel_Al[:, 1], np.ones(len(DeAbel_Al))
    # x_axis, y_axis, dy = DeAbel_H_beta[:, 0], DeAbel_H_beta[:, 1], np.ones(len(DeAbel_H_beta))
    # x_axis, y_axis, dy = DeAbel_H_beta_red[:, 0], DeAbel_H_beta_red[:, 1], np.ones(len(DeAbel_H_beta_red))  
    # x_axis, y_axis, dy = ArI_asymm[:, 0], ArI_asymm[:, 1], np.ones(len(ArI_asymm))
    # x_axis, y_axis, dy = NeI_asymm[:, 0], NeI_asymm[:, 1], np.ones(len(NeI_asymm)) 

    Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting = Voigt_Fit_Func(x_axis, y_axis, dy)

    # def voigt(x, a1, a2, a3, a4):
    #     N = np.real(wofz((1j*a3)/(a4*np.sqrt(2))))
    #     return (a1/N) * np.real(wofz((x-a2+1j*a3)/(a4*np.sqrt(2))))

    def OLS():
        base = 1.0
        height = np.max(y_axis) - base
        center = x_axis[np.argmax(y_axis)]
        half_height = (height + base)/2

        indx = np.argmin(np.fabs(half_height - y_axis))

        fwhm_l = 2*np.fabs(x_axis[indx] - center)
        fwhm_g = fwhm_l

        a_start = np.array([base, height, center, fwhm_l, fwhm_g], dtype=float)

        print(a_start)

        indx_fix, value_fix = np.array([], dtype=int), np.array([], dtype=a_start.dtype)

        a_start[indx_fix] = value_fix

        Lambda = 0.001
        tol = 1e-3
        iterations = 200

        a, Delta_a, chi_square_value, reduced_chi_square, iterations = Marquardt_Levenberg(x_axis, y_axis, dy, Fit_Function, a_start, Lambda, hess_matrix, chi_square, calc_coeff_correction, tol, iterations, weighting, indx_fix, value_fix)

        temp = np.zeros(len(a_start), dtype=a_start.dtype)
        temp[np.isin(np.arange(len(temp)), indx_fix)] = 0.0
        temp[~np.isin(np.arange(len(temp)), indx_fix)] = Delta_a
        Delta_a = temp

        def Voigt(x, a):
            z = np.sqrt(np.log(2)) / a[4] * (2 * (x - a[2]) + 1j * a[3])
            z_norm = (np.sqrt(np.log(2)) / a[4]) * 1j * a[3]

            return a[0] + (a[1]/np.real(wofz(z_norm))) * np.real(wofz(z))


        def area_of_line(a):
            x_area = np.linspace(np.min(x_axis), np.max(x_axis), 8000)
            y_area = Voigt(x_area, a)
            return np.trapezoid(y_area - a[0], x_area)

        def replace(a, i, val):
            b = a.copy()
            b[i] = val
            return b
        
        fixed = set(indx_fix.tolist())
        dA = np.zeros_like(a)
        for i in range(1, 5):
            if i in fixed:
                continue
            else:
                hi = 0.01*max(1.0, abs(a[i]))   # good “default” step
                dA[i] = dfridr(lambda t: area_of_line(replace(a, i, t)),
                            x=a[i], h=hi)

        sigma_A_sq = 0.0
        for i in range(1, 5):
            if i in fixed:
                continue
            else:
                sigma_A_sq += (dA[i]**2) * (Delta_a[i]**2)

        area = area_of_line(a)
        delta_A = np.sqrt(sigma_A_sq)

        size = 2000
        a0_mc = np.random.normal(loc=a[0], scale=Delta_a[0], size=size)
        a1_mc = np.random.normal(loc=a[1], scale=Delta_a[1], size=size)
        a2_mc = np.random.normal(loc=a[2], scale=Delta_a[2], size=size)
        a3_mc = np.random.normal(loc=a[3], scale=Delta_a[3], size=size)
        a4_mc = np.random.normal(loc=a[4], scale=Delta_a[4], size=size)

        areas_mc = np.empty(len(a0_mc))

        for i in range(len(a0_mc)):
            a_mc = np.array([a0_mc[i], a1_mc[i], a2_mc[i], a3_mc[i], a4_mc[i]])
            areas_mc[i] = area_of_line(a_mc)

        # rezultat
        area_mean = np.mean(areas_mc)
        area_std = np.std(areas_mc, ddof=1)

        print("Povrsina_MC =", area_mean)
        print("Greska povrsine_MC =", area_std)
        print('----------------------------')


        def print_text_OLS():
            print(f'     Base line: {a[0]} ± {Delta_a[0]}')
            print(f'     Height: {a[1]} ± {Delta_a[1]} ')
            print(f'     Center: {a[2]} ± {Delta_a[2]} ')
            print(f'     WL: {a[3]} ± {Delta_a[3]} ')
            print(f'     WG: {a[4]} ± {Delta_a[4]} ')
            
            print(f'     Area: {area} ±  {delta_A}')
            # # print(f'     Area_trap: {area_trap}')
            # print(f'     FWHM: {FWHM}')
            print('')
            print(f'   Statistics:')
            print(f'     Number of fitting points: {len(x_axis)}')
            print(f'     Chi-Square: {chi_square_value}')
            print(f'     Reduced Chi-Square: {reduced_chi_square}')
            print(f'     Number of iterations: {iterations}')
            # print(f'     Reduced Chi-Square: {reduced_chi_square}')
            print('')

        def output_print(print_text_OLS):
            if weighting == 0:
                print('VOIGT NON-WEIGHTED FIT REPORT:')
                print_text_OLS()
            
            else:
                print('VOIGT WEIGHTED FIT REPORT:')
                print_text_OLS()


        def fit_drawing():

            x_draw_points = np.linspace(np.min(x_axis), np.max(x_axis), 5000)

            z = np.sqrt(np.log(2)) / a[4] * (2 * (x_draw_points - a[2]) + 1j * a[3])
            z_norm = (np.sqrt(np.log(2)) / a[4]) * 1j * a[3]

            y_draw_points = a[0] + (a[1]/np.real(wofz(z_norm))) * np.real(wofz(z))

            fig = plt.figure(figsize=(12, 12), facecolor='lightgray', edgecolor='red', dpi=150)

            sub_plot1 = fig.add_subplot(111)

            if weighting == 0:
                sub_plot1.scatter(x_axis, y_axis, color='black', s=3**2)
            else:
                sub_plot1.errorbar(x_axis, y_axis, yerr=dy, fmt = 'o', label='Experimental points', 
                                    capsize=2, elinewidth=0.5, ecolor='black', mfc='black', mec='black', ms=4, mew=0.5, zorder=1)
            sub_plot1.plot(x_draw_points, y_draw_points, color='red', zorder=2)

            # sub_plot1.legend(loc='best', prop={'family': 'Times New Roman', 'weight': 'normal', 'style': 'italic', 'size': 8})
            sub_plot1.set_title('Voigt', font='Times New Roman')
            sub_plot1.set_xlabel('$x$', font='Times New Roman', fontstyle='italic', fontsize=10, fontweight='light')
            sub_plot1.set_ylabel('y', font='Times New Roman', fontstyle='normal', fontsize=10, fontweight='light')

            plt.show()

        output_print(print_text_OLS)
        fit_drawing()

        return a, Delta_a


    OLS()

    