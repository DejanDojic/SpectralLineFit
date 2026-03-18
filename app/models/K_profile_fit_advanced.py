import numpy as np
from matplotlib import pyplot as plt
import sys
import os
import csv
from scipy.special import wofz

from app.vendor.Routine.Chi_Square_Error_Routine import chi_square
from app.vendor.Routine.Gauss_elimination_Pivoting import gauss_elimin_pivot

def resource_path(relative_path: str) -> str:
    """
    Get absolute path to resource, works for dev and for PyInstaller.
    """
    if hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)

CURRENT_EMITTER = "neutral"

def set_emitter_K(emitter: str):
    global CURRENT_EMITTER
    emitter = str(emitter).strip().lower()

    if emitter == "charged":
        emitter = "ion"   # zbog kompatibilnosti sa ostatkom koda

    if emitter not in ("neutral", "ion"):
        raise ValueError(f"Unknown emitter: {emitter}")

    CURRENT_EMITTER = emitter


def K_profile_Fit_Function(x_axis, y_axis, dy):
    beta_hooper = np.array([
        0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.3, 1.4, 1.5,
        1.6, 1.7, 1.8, 1.9, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0
    ])

    interpol_param_neutral = np.genfromtxt(resource_path("app\\models\\interpolating_parameters_neutral.txt"),dtype=float,delimiter="\t")
    interpol_param_charged = np.genfromtxt(resource_path("app\\models\\interpolating_parameters_charged.txt"),dtype=float,delimiter="\t")
    
    def choose_emiter():
        if CURRENT_EMITTER == 'neutral':
            return interpol_param_neutral
        elif CURRENT_EMITTER == 'ion':
            return interpol_param_charged
        else:
            raise ValueError(f"Unknown CURRENT_EMITTER: {CURRENT_EMITTER}")

    # -----------------------------
    # Factory: pravi "model" za dati znak (+1 ili -1)
    # -----------------------------
    def make_model(sign):
        s = float(sign)  # +1 or -1

        def Fit_Function(a, x_axis, indx_fix, value_fix):
            # IMPORTANT: copy da ne menjaš originalni 'a' u LM iteracijama
            # a = np.array(a, dtype=float, copy=True)
            a[indx_fix] = value_fix

            z = np.sqrt(np.log(2)) / a[4] * (
                (2 * (x_axis - a[2])[None, :])
                + s * (-a[3] * a[5] ** (4 / 3) * beta_hooper[:, None] ** 2)
                + 1j * a[3]
            )

            z_norm = np.sqrt(np.log(2)) / a[4] * (
                s * (-a[3] * a[5] ** (4 / 3) * beta_hooper ** 2)
                + 1j * a[3]
            )

            R = 0.0 + (0.8 - 0.0) / (1 + np.exp(-a[6]))
            w_beta = np.array([np.polyval(row[::-1], R) for row in choose_emiter()])

            f = w_beta[:, None] * np.real(wofz(z))
            f_norm = w_beta * np.real(wofz(z_norm))

            K_profile = np.trapezoid(f, beta_hooper, axis=0)
            norm = np.trapezoid(f_norm, beta_hooper)

            K_profile = a[0] + (a[1] / norm) * K_profile
            return K_profile

        def hess_matrix(a, Lambda, indx_fix, value_fix):
            chi_square_value, residuals = chi_square(a, x_axis, y_axis, dy, Fit_Function, indx_fix, value_fix)

            # copy + fixing kao i u Fit_Function (da bude konzistentno)
            a = np.array(a, dtype=float, copy=True)
            a[indx_fix] = value_fix

            z = np.sqrt(np.log(2)) / a[4] * (
                2 * ((x_axis - a[2])[None, :])
                + s * (-a[3] * a[5] ** (4 / 3) * beta_hooper[:, None] ** 2)
                + 1j * a[3]
            )
            z_norm = np.sqrt(np.log(2)) / a[4] * (
                s * (-a[3] * a[5] ** (4 / 3) * beta_hooper ** 2)
                + 1j * a[3]
            )

            w_z = wofz(z)
            w_z_der = 1j * 2 / np.sqrt(np.pi) - 2 * z * w_z

            w_z_norm = wofz(z_norm)
            w_z_norm_der = 1j * 2 / np.sqrt(np.pi) - 2 * z_norm * w_z_norm

            R = 0.0 + (0.8 - 0.0) / (1 + np.exp(-a[6]))
            w_beta = np.array([np.polyval(row[::-1], R) for row in choose_emiter()])

            f = w_beta[:, None] * np.real(w_z)
            I = np.trapezoid(f, beta_hooper, axis=0)
            f_norm = w_beta * np.real(w_z_norm)
            I_norm = np.trapezoid(f_norm, beta_hooper)

            a_der_arr = []

            a0_der = np.ones(len(x_axis), dtype=float)
            a_der_arr.append(a0_der)

            a1_der = I / I_norm
            a_der_arr.append(np.array(a1_der))

            f_2 = -(a[1] / a[4]) * 2 * np.sqrt(np.log(2)) * w_beta[:, None] * np.real(w_z_der)
            a2_der = np.trapezoid(f_2, beta_hooper, axis=0) / I_norm
            a_der_arr.append(np.array(a2_der))

            f_3 = (1 / a[4]) * np.sqrt(np.log(2)) * w_beta[:, None] * np.real(
                w_z_der * (1j - a[5] ** (4 / 3) * beta_hooper[:, None] ** 2)
            )
            f_3_norm = (1 / a[4]) * np.sqrt(np.log(2)) * w_beta * np.real(
                w_z_norm_der * (1j - a[5] ** (4 / 3) * beta_hooper ** 2)
            )

            I_3_der = np.trapezoid(f_3, beta_hooper, axis=0)
            I_3_norm_der = np.trapezoid(f_3_norm, beta_hooper)

            a3_der = a[1] * ((I_3_der * I_norm - I * I_3_norm_der) / I_norm ** 2)
            a_der_arr.append(np.array(a3_der))

            f_4 = -(1 / a[4]) * w_beta[:, None] * np.real(z * w_z_der)
            f_4_norm = -(1 / a[4]) * w_beta * np.real(z_norm * w_z_norm_der)

            I_4_der = np.trapezoid(f_4, beta_hooper, axis=0)
            I_4_norm_der = np.trapezoid(f_4_norm, beta_hooper)

            a4_der = a[1] * ((I_4_der * I_norm - I * I_4_norm_der) / I_norm ** 2)
            a_der_arr.append(np.array(a4_der))

            # a5: ovde je u tvom kodu jedina razlika bila znak; sad je to "s * (...)"
            f_5 = s * (-( (a[3] * a[5] ** (1 / 3)) / a[4]) * (4 / 3) * beta_hooper[:, None] ** 2 *
                        np.sqrt(np.log(2)) * w_beta[:, None] * np.real(w_z_der))
            f_5_norm = s * (-( (a[3] * a[5] ** (1 / 3)) / a[4]) * (4 / 3) * beta_hooper ** 2 *
                             np.sqrt(np.log(2)) * w_beta * np.real(w_z_norm_der))

            I_5_der = np.trapezoid(f_5, beta_hooper, axis=0)
            I_5_norm_der = np.trapezoid(f_5_norm, beta_hooper)

            a5_der = a[1] * ((I_5_der * I_norm - I * I_5_norm_der) / I_norm ** 2)
            a_der_arr.append(np.array(a5_der))

            fix_map = dict(zip(indx_fix, value_fix))
            if fix_map.get(6, None) != -np.inf:
                R_der = (0.8 - 0.0) * np.exp(-a[6]) / (1 + np.exp(-a[6])) ** 2
            else:
                R_der = 0.0

            w_beta_6 = np.array([np.polyval(np.polyder(row[::-1]), R) * R_der for row in choose_emiter()])

            f_6 = w_beta_6[:, None] * np.real(w_z)
            f_6_norm = w_beta_6 * np.real(w_z_norm)

            I_6_der = np.trapezoid(f_6, beta_hooper, axis=0)
            I_6_norm_der = np.trapezoid(f_6_norm, beta_hooper)

            a6_der = a[1] * ((I_6_der * I_norm - I * I_6_norm_der) / I_norm ** 2)
            a_der_arr.append(np.array(a6_der))

            matrix = np.zeros((len(a), len(a)), dtype=float)
            s_vec = np.zeros(len(a), dtype=float)

            for i in range(len(a)):
                s_vec[i] = np.sum((residuals * a_der_arr[i]) / dy ** 2)
                for k in range(len(a)):
                    matrix[i, k] = np.sum((a_der_arr[i] * a_der_arr[k]) / dy ** 2)
                    matrix[k, i] = matrix[i, k]

            matrix[np.diag_indices_from(matrix)] += Lambda

            # This applies when parameters fixing is needed.
            mask = ~np.isin(np.arange(matrix.shape[0]), indx_fix)
            matrix = matrix[mask, :][:, mask]
            s_vec = s_vec[mask]

            return matrix, s_vec

        def calc_coeff_correction(a, Lambda, indx_fix, value_fix):
            matrix, s_vec = hess_matrix(a, Lambda, indx_fix, value_fix)
            delta_a = gauss_elimin_pivot(matrix, s_vec)
            return delta_a

        weighting = 0 if np.allclose(dy, 1.0) else 137

        return Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting


    model_minus = make_model(sign=-1.0)
    model_plus = make_model(sign=+1.0)

    # Vrati oba modela (minimalno invazivno)
    return model_minus, model_plus

if __name__ == '__main__':

    from app.vendor.Routine.Reading_Files_Three_Columns import import_data
    from app.vendor.Routine.Romberg_Integration_Routine import romberg
    from app.vendor.Routine.Ridder_Differentiation_Routine import dfridr
    from app.vendor.Routine.Fit_Routine.Marquardt_Levenberg_Routine import Marquardt_Levenberg
    from app.vendor.Routine.Fit_Routine.DLS_Fit_Routine import DLS_Fit_Routine


    file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\j profile advanced\\Generated_K_profile_advanced_NO_errors.txt'
    # file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\j profile advanced\\Generated_K_profile_advanced_WITH_errors.txt'
    # file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\Gaussian\\Generated_Gauss_Distribution_NO_errors.txt'
    # file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\Lorentzian\\Generated_Lorentz_Distribution.txt'
    # file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\j profile\\Generated_K_profile_wg_greater_than_wl.txt'
    # file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\Voigt\\Generated_Voigt_Distribution_no_errors.txt'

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

    base = 0.0
    height = np.max(y_axis) - base
    center = x_axis[np.argmax(y_axis)]
    half_height = (height + base)/2

    indx = np.argmin(np.fabs(half_height - y_axis))

    fwhm = 2 * np.fabs(x_axis[indx] - center)

    # Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting = K_profile_Fit_Function(x_axis, y_axis, dy)

    model_minus, model_plus = K_profile_Fit_Function(x_axis, y_axis, dy)


    def OLS():

        beta_hooper = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.3, 1.4, 1.5,
                 1.6, 1.7, 1.8, 1.9, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        H_beta_neut = np.genfromtxt(resource_path("app/models/H_beta_Hooper_neutral.txt"),
                                dtype=float, delimiter='\t')
        H_beta_neut = np.genfromtxt(resource_path("app/models/H_beta_Hooper_charged.txt"),
                                dtype=float, delimiter='\t')

        interpol_param_neutral = np.genfromtxt(resource_path("app/models/interpolating_parameters_neutral.txt"),
                                dtype=float, delimiter='\t')
        interpol_param_charged = np.genfromtxt(resource_path("app/models/interpolating_parameters_charged.txt"),
                                dtype=float, delimiter='\t')
        
        def choose_emiter():
            if CURRENT_EMITTER == 'neutral':
                return interpol_param_neutral
            elif CURRENT_EMITTER == 'ion':
                return interpol_param_charged
            else:
                raise ValueError(f"Unknown CURRENT_EMITTER: {CURRENT_EMITTER}")

        # a_start = np.array([2.0, height, center, 0.2, 0.05, 0.05, 0.3], dtype=float) # base, height, center, wj, wg, A, R # Helium 388.9 nm
        a_start = np.array([base, height, center, fwhm, fwhm, 0.2, np.log((0.5-0.0)/(0.8-0.5))], dtype=float) # base, height, center, wj, wg, A, R
        # a_start = np.array([0.0, 50.0, 600.0, 1.0, 1.0, 0.1, 0.8]) # base, height, center, wj, wg, A, R
        indx_fix = np.array([], dtype=int)

        print(a_start)

        R_fix = 0.2
        if R_fix != 0.0:
            a6_fix = np.log((R_fix-0.0)/(0.8-R_fix))   
        else:
            a6_fix = - np.inf

        value_fix = np.array([], dtype=a_start.dtype)

        #-------------------------------------------------------------------
        # If We parameter is 0.0, A and R will automatically be set to 0.0
        # if A parameter is 0.0, R will be automatically set to 0.0.
        fix_map = dict(zip(indx_fix, value_fix))

        if fix_map.get(3, None) == 0.0:
            indx_fix = np.concatenate((indx_fix, np.array([5, 6])))
            value_fix = np.concatenate((value_fix, np.array([0.0, - np.inf])))

        if fix_map.get(5, None) == 0.0: 
            indx_fix = np.concatenate((indx_fix, np.array([6])))
            value_fix = np.concatenate((value_fix, np.array([-np.inf])))
        #-------------------------------------------------------------------

        a_start[indx_fix] = value_fix

        Lambda = 0.001
        tol = 1e-3
        iterations = 200

        def try_fit(model, label):
            Fit_Function, hess_matrix, chi_square_fun, calc_coeff_correction, weighting = model

            try:
                # a0 = a_start.copy()  # <-- svež start
                a, Delta_a_free, chi_sq, red_chi_sq, iters = Marquardt_Levenberg(
                    x_axis, y_axis, dy,
                    Fit_Function,
                    a_start,
                    Lambda,
                    hess_matrix,
                    chi_square_fun,
                    calc_coeff_correction,
                    tol,
                    iterations,
                    weighting,
                    indx_fix, value_fix
                )

                Delta_a = np.zeros_like(a_start, dtype=float)
                mask_free = ~np.isin(np.arange(len(a_start)), indx_fix)
                Delta_a[mask_free] = Delta_a_free

                stdev_y_axis = np.sum((y_axis - np.mean(y_axis))**2)
                R_squared = 1 - chi_sq / stdev_y_axis

                return {
                    "ok": True,
                    "label": label,
                    "a": a,
                    "Delta_a": Delta_a,
                    "chi_sq": chi_sq,
                    "red_chi_sq": red_chi_sq,
                    "iters": iters,
                    "weighting": weighting,
                    "R2": R_squared,
                }

            except Exception as e:
                return {"ok": False, 
                        "label": label, 
                        "error": repr(e)}


        # --- u OLS() ---
        res_plus  = try_fit(model_plus,  "plus")
        res_minus = try_fit(model_minus, "minus")

        results = [res_plus, res_minus]

        # 1) filtriraj validne
        valid = [r for r in results if r["ok"]]

        # 2) choose the lowest reduced chi-square
        best = min(valid, key=lambda r: r["red_chi_sq"])

        s = None
        if best['label'] == 'minus':
            s=-1
        elif best['label'] == 'plus':
            s=+1

        def K_profile(x, a):
            z = np.sqrt(np.log(2))/a[4] * (2*((x - a[2])[None, :])  
                                                    + s* (- a[3]*a[5]**(4/3)*beta_hooper[:, None]**2) 
                                                    + 1j*a[3])
            z_norm = np.sqrt(np.log(2))/a[4] * ( 
                s* (- a[3]*a[5]**(4/3)*beta_hooper**2) + 1j*a[3])

            w_beta = np.array([np.polyval(row[::-1], 0.0 + (0.8-0.0)/(1+np.exp(-a[6]))) for row in choose_emiter()])

            f = w_beta[:, None] * np.real(wofz(z))

            f_norm = w_beta * np.real(wofz(z_norm))
            norm = np.trapezoid(f_norm, beta_hooper)

            y = np.trapezoid(f, beta_hooper, axis=0) / norm

            return a[1]*y + a[0]


        def area_of_line(a):
            x_area = np.linspace(np.min(x_axis), np.max(x_axis), 8000)
            y_int = K_profile(x_area, a)
            return np.trapezoid(y_int - a[0], x_area)

        def replace(a, i, val):
            b = a.copy()
            b[i] = val
            return b
        
        fixed = set(indx_fix.tolist())
        dA = np.zeros_like(best['a'])
        for i in range(1, 7):
            if i in fixed:
                continue
            else:
                hi = 0.01*max(1.0, abs(best['a'][i]))   # good “default” step
                dA[i] = dfridr(lambda t: area_of_line(replace(best['a'], i, t)),
                            x=best['a'][i], h=hi)

        sigma_A_sq = 0.0
        for i in range(1, 7):
            if i in fixed:
                continue
            else:
                sigma_A_sq += (dA[i]**2) * (best['Delta_a'][i]**2)

        area = area_of_line(best['a'])
        delta_A = np.sqrt(sigma_A_sq)

        from scipy.optimize import ridder

        from scipy.optimize import ridder

        # FWHM via Ridder root finding method
        def calc_fwhm(a):
            x_grid = np.linspace(np.min(x_axis), np.max(x_axis), 5000)
            y_grid = K_profile(x_grid, a)

            baseline = a[0]
            i_max = np.argmax(y_grid)
            x_peak = x_grid[i_max]
            y_peak = y_grid[i_max]

            y_half = baseline + 0.5 * (y_peak - baseline)

            def g(x):
                return K_profile(np.array([x]), a)[0] - y_half

            # LEVI BRACKET
            left_bracket = None
            for i in range(i_max - 1):
                if (y_grid[i] - y_half) * (y_grid[i+1] - y_half) < 0:
                    left_bracket = (x_grid[i], x_grid[i+1])
                    break

            # DESNI BRACKET
            right_bracket = None
            for i in range(i_max, len(x_grid)-1):
                if (y_grid[i] - y_half) * (y_grid[i+1] - y_half) < 0:
                    right_bracket = (x_grid[i], x_grid[i+1])
                    break

            if left_bracket is None or right_bracket is None:
                return np.nan, None, None, x_peak

            x_left = ridder(g, left_bracket[0], left_bracket[1])
            x_right = ridder(g, right_bracket[0], right_bracket[1])

            fwhm = x_right - x_left
            return fwhm, x_left, x_right, x_peak

        FWHM, x_left, x_right, x_peak = calc_fwhm(best['a'])

        
        def fit_drawing():

            x_draw_points = np.linspace(np.min(x_axis), np.max(x_axis), 5000)

            y_draw_points = K_profile(x_draw_points, best['a'])

            fig = plt.figure(figsize=(12, 12), facecolor='lightgray', edgecolor='red', dpi=150)

            sub_plot1 = fig.add_subplot(111)

            if best['weighting'] == 0:
                sub_plot1.scatter(x_axis, y_axis, color='black', s=3**2)
            else:
                sub_plot1.errorbar(x_axis, y_axis, yerr=dy, fmt = 'o', label='Experimental points', 
                                    capsize=2, elinewidth=0.5, ecolor='black', mfc='black', mec='black', ms=4, mew=0.5, zorder=1)
            sub_plot1.plot(x_draw_points, y_draw_points, color='red', zorder=2)

            # sub_plot1.legend(loc='best', prop={'family': 'Times New Roman', 'weight': 'normal', 'style': 'italic', 'size': 8})
            sub_plot1.set_title('K Profile', font='Times New Roman')
            sub_plot1.set_xlabel('$x$', font='Times New Roman', fontstyle='italic', fontsize=10, fontweight='light')
            sub_plot1.set_ylabel('y', font='Times New Roman', fontstyle='normal', fontsize=10, fontweight='light')

            plt.show()

            return x_draw_points, y_draw_points

        def smart_format(x, threshold=1e-4, sig=5):
            if abs(x) < threshold:
                return format(x, f".{sig}e")
            else:
                return format(x, f".{sig}g")

        def print_text_OLS():
            print(f'     Base line: {smart_format(best['a'][0])} ± {smart_format(best['Delta_a'][0])}')
            print(f'     Height_center: {smart_format(best['a'][1])} ± {smart_format(best['Delta_a'][1])} ')
            print(f'     Center: {smart_format(best['a'][2])} ± {smart_format(best['Delta_a'][2])} ')
            print(f'     We: {smart_format(best['a'][3])} ± {smart_format(best['Delta_a'][3])} ')
            print(f'     WG: {smart_format(best['a'][4])} ± {smart_format(best['Delta_a'][4])} ')
            # print(f'     Wt: {a[3]*(1+1.75*a[5]*(1-0.75*np.fabs(0.5)))} ± ') # Total Stark FWHM. Here D is set to 1. Ion dynamics is negliglible (by me) 
            print(f'     A:      {smart_format(best['a'][5])} ± {smart_format(best['Delta_a'][5])} ')
            # print(f'     u:      {a[6]} ± {Delta_a[6]} ')
            if best['a'][6] == -np.inf:
                print(f'     R:      {0.0} ± {0.0} ')

            else:
                print(f'     R:      {smart_format(0.0 + (0.8-0.0)/(1+np.exp(-best['a'][6])))} ± {smart_format(best['Delta_a'][6] * (0.8-0.0)*np.exp(-best['a'][6])/(1+np.exp(-best['a'][6]))**2)} ')
            # print(f'     Area: {area}')
            # print(f'     FWHM: {FWHM}')
            if s == +1:
                if best['a'][6] == -np.inf:
                    print(f'     Skewness: Line is symmetric')
                else:
                    print(f'     Skewness: Positive')
            elif s == -1:
                if best['a'][6] == -np.inf:
                    print(f'     Skewness: Line is symmetric')
                else:
                    print(f'     Skewness: Negative')
            # print(f'     Shift: {smart_format(x_draw_points[np.argmax(y_draw_points)] - a[2])} ')

            print(f'     Area: {smart_format(area)} ± {smart_format(delta_A)}')
            print(f'     Left width:  {smart_format(x_peak - x_left)}')
            print(f'     Right width: {smart_format(x_right - x_peak)}')
            print(f'     FWHM:        {smart_format(FWHM)}')
            print(f'     Peak shift:  {smart_format(x_peak - best["a"][2])}')

            print('')
            print(f'   Statistics:')
            print(f'     Number of fitting points: {len(x_axis)}')
            print(f'     Number of iterations: {best['iters']}')
            print(f'     Chi-Square: {smart_format(best['chi_sq'])}')
            print(f'     Reduced Chi-Square: {smart_format(best['red_chi_sq'])}')
            print(f'     R^2: {round(best['R2'], 5)}')
            print('')

            print(best['a'][0], best['a'][1], best['a'][2], best['a'][3], best['a'][4], best['a'][5])

        def output_print(print_text_OLS):
            if best['weighting'] == 0:
                print('K PROFILE NON-WEIGHTED FIT REPORT:')
                print_text_OLS()
            
            else:
                print('K PROFILE WEIGHTED FIT REPORT:')
                print_text_OLS()
        
        output_print(print_text_OLS)
        fit_drawing()

    #     return a, Delta_a
    
    OLS()
