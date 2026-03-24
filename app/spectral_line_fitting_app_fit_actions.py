import numpy as np
import os
from scipy.special import wofz
from scipy.optimize import ridder
from dataclasses import dataclass

from PyQt5.QtWidgets import QMessageBox, QColorDialog
from PyQt5.QtGui import QColor

from app.fit_engine import FitEngine
from app.models.K_profile_fit_advanced import set_emitter_K
from app.models.j_profile_fit_advanced import set_emitter_j

from app.fit_report_window import FitReportWindow


# -------------------------
# ParamSpec + helpers
# -------------------------
@dataclass(frozen=True)
class ParamSpec:
    name: str                 # za report i error poruke
    init_widget: object       # QLineEdit (ili slično)
    fix_check: object | None  # QCheckBox (može None ako nema fiksiranje)
    fix_entry: object | None  # QLineEdit (može None)


def _read_float(lineedit, name: str) -> float:
    """Read float from QLineEdit; raise ValueError with a clean message."""
    txt = lineedit.text().strip().replace(",", ".")
    if txt == "":
        raise ValueError(f"Missing value: {name}")
    return float(txt)


def _get_int_spin(spinbox, name: str) -> int:
    """Read integer from QSpinBox."""
    try:
        return int(spinbox.value())
    except Exception:
        raise ValueError(f"Invalid value in {name}")


def _get_float_combo(combo, name: str) -> float:
    """Read float from QComboBox current text (supports 1e-4, 0.0001...)."""
    txt = combo.currentText().strip()
    if txt == "":
        raise ValueError(f"Missing value: {name}")
    token = txt.split()[0].replace(",", ".")
    return float(token)


def _get_fit_settings(self):
    tol = _get_float_combo(self.ui.Tolerancy_combo, "Tolerance")
    iterations = _get_int_spin(self.ui.Iterations_spin, "Iterations")
    return tol, iterations


def _get_draw_settings(self):
    n_points = int(self.ui.FittingPoints_spin.value())
    fit_color = getattr(self, "fit_color", "#ffffff")
    return n_points, fit_color


def _get_initial_params(self, params: list[ParamSpec]) -> np.ndarray:
    a_start = []
    for p in params:
        a_start.append(_read_float(p.init_widget, f"Initial {p.name}"))
    return np.array(a_start, dtype=float)


def _get_fixed_params(self, params: list[ParamSpec]):
    indx_fix = []
    value_fix = []
    for i, p in enumerate(params):
        if p.fix_check is not None and p.fix_check.isChecked():
            if p.fix_entry is None:
                raise ValueError(f"Missing fix entry for {p.name}")
            v = _read_float(p.fix_entry, f"Fixed {p.name}")
            indx_fix.append(i)
            value_fix.append(v)
    return np.array(indx_fix, dtype=int), np.array(value_fix, dtype=float)


# -------------------------
# Simple y-models (for draw when engine does not return fit_function_draw)
# -------------------------

import numpy as np

from app.vendor.Routine.Chi_Square_Error_Routine import chi_square
from app.vendor.Routine.Gauss_elimination_Pivoting import gauss_elimin_pivot




def _gaussian_y(x, a0, a1, a2, a3):
    return a0 + a1 * np.exp((-4.0 * np.log(2.0) * (x - a2) ** 2) / (a3 ** 2))


def _lorentzian_y(x, a0, a1, a2, a3):
    return a0 + a1 / (1.0 + (2.0 * (x - a2) / a3) ** 2)


def _voigt_y(x, a0, a1, a2, a3, a4):
    """Voigt with a1 = peak height, a3=FWHM_L, a4=FWHM_G (same convention as your Voigt_Fit_Func)."""
    z = (np.sqrt(np.log(2.0)) / a4) * (2.0 * (x - a2) + 1j * a3)
    z_norm = (np.sqrt(np.log(2.0)) / a4) * (1j * a3)
    return a0 + (a1 / np.real(wofz(z_norm))) * np.real(wofz(z))

def _smart_format_for_file(x, threshold=1e-12, sig=10):
    try:
        x = float(x)
    except Exception:
        return str(x)

    if not np.isfinite(x):
        return str(x)

    if abs(x) < threshold and x != 0.0:
        return format(x, f".{sig}e")
    return format(x, f".{sig}g")


def _save_best_fit_parameters_txt(self):
    """
    Automatically save best-fit parameters to:
        C:\\PyTemp\\BestFitParameters.txt

    File format:
        - first row: header with parameter names
        - second row: fitted values
        - third row: parameter errors
    """
    res = getattr(self, "last_fit_result", None)
    if res is None:
        return

    model = getattr(self, "last_fit_model", "Fit")
    params = getattr(self, "last_fit_params", None)

    a = np.asarray(res.get("a", []), dtype=float)
    da = np.asarray(res.get("Delta_a", []), dtype=float)

    folder = "C:\\PyTemp"
    file_path = os.path.join(folder, "BestFitParameters.txt")

    os.makedirs(folder, exist_ok=True)

    header_names = []
    value_row = []
    error_row = []

    # If ParamSpec names exist, use them. Otherwise fallback to a[i]
    if params is not None:
        names = [p.name for p in params]
    else:
        names = [f"a[{i}]" for i in range(len(a))]

    # Special handling for K profile:
    # internal parameter a[6] is u, but user wants R
    if model == "K profile" and len(a) >= 7:
        for i, name in enumerate(names):
            if i == 6:
                header_names.append("R")
                if np.isneginf(a[6]):
                    R = 0.0
                    dR = 0.0
                elif np.isposinf(a[6]):
                    R = 0.8
                    dR = 0.0
                else:
                    expu = np.exp(-a[6])
                    R = 0.8 / (1.0 + expu)
                    dR = da[6] * 0.8 * expu / (1.0 + expu)**2

                value_row.append(_smart_format_for_file(R))
                error_row.append(_smart_format_for_file(dR))
            else:
                header_names.append(name)
                value_row.append(_smart_format_for_file(a[i]))
                error_row.append(_smart_format_for_file(da[i]))

    elif model == "j profile" and len(a) >= 6:
        for i, name in enumerate(names):
            if i == 5:
                header_names.append("R")
                if np.isneginf(a[5]):
                    R = 0.0
                    dR = 0.0
                elif np.isposinf(a[5]):
                    R = 0.8
                    dR = 0.0
                else:
                    expu = np.exp(-a[5])
                    R = 0.8 / (1.0 + expu)
                    dR = da[5] * 0.8 * expu / (1.0 + expu)**2

                value_row.append(_smart_format_for_file(R))
                error_row.append(_smart_format_for_file(dR))
            else:
                header_names.append(name)
                value_row.append(_smart_format_for_file(a[i]))
                error_row.append(_smart_format_for_file(da[i]))
    else:
        for i, name in enumerate(names):
            header_names.append(name)
            value_row.append(_smart_format_for_file(a[i]))
            error_row.append(_smart_format_for_file(da[i]))

    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(f"Model\t{model}\n")
            f.write("\t".join(header_names) + "\n")
            f.write("\t".join(value_row) + "\n")
            f.write("\t".join(error_row) + "\n")
            area = res.get("area", None)

            delta_area = res.get("delta_area", None)

            if area is not None:
                f.write("Area\n")
                f.write(f"{_smart_format_for_file(area)}\n")

            if delta_area is not None:
                f.write("Delta_Area\n")
                f.write(f"{_smart_format_for_file(delta_area)}\n")
    except Exception as e:
        # silently ignore or print; no popup needed
        print(f"Failed to save BestFitParameters.txt: {e}")


# -------------------------
# Fit color
# -------------------------
def choose_fit_color(self):
    """Open color palette and store selected fit color."""
    current = getattr(self, "fit_color", "#ffffff")
    color = QColorDialog.getColor(QColor(current), self, "Select Fit Color")
    if not color.isValid():
        return

    self.fit_color = color.name()  # "#rrggbb"

    # color the button
    try:
        self.ui.FitColor_button.setStyleSheet(
            f"background-color: {self.fit_color}; border: 1px solid #444;"
        )
    except Exception:
        pass

    # recolor already drawn fit line
    if getattr(self, "_fit_line", None) is not None:
        try:
            self._fit_line.set_color(self.fit_color)
            self.canvas.draw_idle()
        except Exception:
            pass

# Calculating FWHM
def _calc_fwhm_generic(x_min, x_max, y_model_func, a, center_index=2, n_grid=3000):
    """
    Generic FWHM calculator from an arbitrary model y(x, a).

    Returns:
        FWHM, left_width, right_width, peak_shift, y_peak, x_peak
    """
    x_grid = np.linspace(float(x_min), float(x_max), n_grid)
    y_grid = y_model_func(x_grid, a)

    if len(y_grid) == 0 or not np.all(np.isfinite(y_grid)):
        return np.nan, np.nan, np.nan, np.nan

    baseline = a[0]
    i_max = int(np.argmax(y_grid))
    x_peak = x_grid[i_max]
    y_peak = y_grid[i_max]

    y_half = baseline + 0.5 * (y_peak - baseline)

    def g(x_val):
        y_val = y_model_func(np.array([x_val], dtype=float), a)
        return float(y_val[0] - y_half)

    # left bracket
    left_bracket = None
    for i in range(i_max):
        y1 = y_grid[i] - y_half
        y2 = y_grid[i + 1] - y_half
        if y1 == 0.0:
            left_bracket = (x_grid[i], x_grid[i])
            break
        if y1 * y2 < 0.0:
            left_bracket = (x_grid[i], x_grid[i + 1])

    # right bracket
    right_bracket = None
    for i in range(i_max, len(x_grid) - 1):
        y1 = y_grid[i] - y_half
        y2 = y_grid[i + 1] - y_half
        if y1 == 0.0:
            right_bracket = (x_grid[i], x_grid[i])
            break
        if y1 * y2 < 0.0:
            right_bracket = (x_grid[i], x_grid[i + 1])
            break

    if left_bracket is None or right_bracket is None:
        return np.nan, np.nan, np.nan, np.nan

    if left_bracket[0] == left_bracket[1]:
        x_left = left_bracket[0]
    else:
        x_left = ridder(g, left_bracket[0], left_bracket[1])

    if right_bracket[0] == right_bracket[1]:
        x_right = right_bracket[0]
    else:
        x_right = ridder(g, right_bracket[0], right_bracket[1])

    FWHM = x_right - x_left
    left_width = x_peak - x_left
    right_width = x_right - x_peak
    peak_shift = x_peak - a[center_index]

    return float(FWHM), float(left_width), float(right_width), float(peak_shift), float(y_peak), float(x_peak)

# -------------------------
# Generic runner
# -------------------------
def _run_fit(self, *, model_name: str, y_model_func, params: list[ParamSpec]):
    # 1) ensure we have selected points
    x = getattr(self, "x_fit", None)
    y = getattr(self, "y_fit", None)
    dy = getattr(self, "dy_fit", None)

    if x is None or y is None or dy is None or len(x) == 0:
        QMessageBox.warning(
            self,
            f"{model_name} Fit",
            "No fitting points selected.\nUse the line selection tool first.",
        )
        return

    # 2) initial params
    try:
        a_start = _get_initial_params(self, params)
        if model_name == "K profile":
            R0 = float(a_start[6])  # from init_R_entry (user R)

            eps = 1e-15  # mala tolerancija
            if R0 <= 0.0:
                a_start[6] = -np.inf
            elif R0 >= 0.8:
                a_start[6] = np.inf   # R=0.8 -> u=+inf (asymptote)
            else:
                a_start[6] = np.log(R0 / (0.8 - R0))
        
        elif model_name == "j profile":
            R0 = float(a_start[5])  # user enters R
            if R0 <= 0.0:
                a_start[5] = -np.inf
            elif R0 >= 0.8:
                a_start[5] = np.inf
            else:
                a_start[5] = np.log(R0 / (0.8 - R0))

    except Exception as e:
        QMessageBox.warning(self, f"{model_name} Fit", str(e))
        return
    
        # K-profile: user enters R, LM uses u = log(R/(0.8-R))
    

    # 3) tol/iters + fixed
    try:
        tol, iterations = _get_fit_settings(self)
        indx_fix, value_fix = _get_fixed_params(self, params)

        # --------------------------------------------
# Special physical constraints for K profile
# --------------------------------------------
        if model_name == "K profile":

            fix_map = dict(zip(indx_fix, value_fix))

            # If We = 0 → A = 0 and R = 0
            if fix_map.get(3, None) == 0.0:
                indx_fix = np.concatenate((indx_fix, np.array([5, 6])))
                value_fix = np.concatenate((value_fix, np.array([0.0, -np.inf])))

            # If A = 0 → R = 0
            if fix_map.get(5, None) == 0.0:
                indx_fix = np.concatenate((indx_fix, np.array([6])))
                value_fix = np.concatenate((value_fix, np.array([-np.inf])))

        if model_name == "K profile" and len(indx_fix) > 0:
            for j, idx in enumerate(indx_fix):
                if idx == 6:  # R is fixed by user -> convert to u
                    Rf = float(value_fix[j])
                    eps = 1e-15  # mala tolerancija

                    if Rf <= 0.0:
                        value_fix[j] = -np.inf
                    elif Rf >= 0.8:
                        value_fix[j] = np.inf
                    else:
                        value_fix[j] = np.log(Rf / (0.8 - Rf))

        # --------------------------------------------
# Special physical constraints for j profile
# --------------------------------------------
        if model_name == "j profile":

            fix_map = dict(zip(indx_fix, value_fix))

            # # If We = 0 → A = 0 and R = 0
            # if fix_map.get(3, None) == 0.0:
            #     indx_fix = np.concatenate((indx_fix, np.array([5, 6])))
            #     value_fix = np.concatenate((value_fix, np.array([0.0, -np.inf])))

            # If A = 0 → R = 0
            if fix_map.get(4, None) == 0.0:
                indx_fix = np.concatenate((indx_fix, np.array([5])))
                value_fix = np.concatenate((value_fix, np.array([-np.inf])))

        if model_name == "j profile" and len(indx_fix) > 0:
            for j, idx in enumerate(indx_fix):
                if idx == 5:  # R is fixed by user -> convert to u
                    Rf = float(value_fix[j])
                    eps = 1e-15  # mala tolerancija

                    if Rf <= 0.0:
                        value_fix[j] = -np.inf
                    elif Rf >= 0.8:
                        value_fix[j] = np.inf
                    else:
                        value_fix[j] = np.log(Rf / (0.8 - Rf))


    except Exception as e:
        QMessageBox.warning(self, f"{model_name} Fit", str(e))
        return

    # 4) engine
    if not hasattr(self, "fit_engine") or self.fit_engine is None:
        self.fit_engine = FitEngine()

    try:
        res = self.fit_engine.fit_ml(
            model_name=model_name,
            x=x,
            y=y,
            dy=dy,
            a_start=a_start,
            Lambda=0.001,
            tol=tol,
            iterations=iterations,
            indx_fix=indx_fix,
            value_fix=value_fix,
        )
    except Exception as e:
        QMessageBox.critical(self, f"{model_name} Fit", f"Fit failed:\n{e}")
        return
    
    # print(a_start)
        # 4b) area + delta_area (classic models)
    a = res["a"]
    da = res["Delta_a"]

    if model_name == "Gaussian" and len(a) >= 4:
        area = a[1]*a[3]*np.sqrt(np.pi/np.log(2))/2
        delta_area = area*np.sqrt((da[1]/a[1])**2 + (da[3]/a[3])**2)

        res["area"] = float(area)
        res["delta_area"] = float(delta_area)

    elif model_name == "Lorentzian" and len(a) >= 4:
        area = a[1]*a[3]*np.pi/2
        delta_area = area*np.sqrt((da[1]/a[1])**2 + (da[3]/a[3])**2)

        res["area"] = float(area)
        res["delta_area"] = float(delta_area)

    elif model_name == "Voigt" and len(a) >= 5:
        def area_of_line(aa: np.ndarray) -> float:
            x_area = np.linspace(float(np.min(x)), float(np.max(x)), 8000)
            y_area = _voigt_y(x_area, *aa)
            return float(np.trapezoid(y_area - aa[0], x_area))

        # centralna vrednost iz najboljeg fita
        area = area_of_line(a)
        fixed = set(indx_fix.tolist())

        sigma2 = 0.0
        for i in range(1, 5):
            if i in fixed:
                continue
            if not np.isfinite(a[i]) or not np.isfinite(da[i]):
                continue

            h = 1e-3 * max(1.0, abs(a[i]))

            aa_p = a.copy()
            aa_m = a.copy()
            aa_p[i] = a[i] + h
            aa_m[i] = a[i] - h

            # preskoci nefizicke tacke za sirine
            if i in (3, 4) and (aa_p[i] <= 0.0 or aa_m[i] <= 0.0):
                continue

            dA_dpi = (area_of_line(aa_p) - area_of_line(aa_m)) / (2.0 * h)
            sigma2 += (dA_dpi ** 2) * (da[i] ** 2)


        res["area"] = float(area)
        res["delta_area"] = float(sigma2)

        def _voigt_model_for_fwhm(x_vals, aa):
            return _voigt_y(x_vals, *aa)

        FWHM, _, _, _, _, _ = _calc_fwhm_generic(
            np.min(x), np.max(x),
            _voigt_model_for_fwhm,
            a,
            center_index=2
        )

        res["FWHM"] = float(FWHM)

        FWHM_approx = 0.5346 * a[3] + np.sqrt(0.2166 * a[3]**2 + a[4]**2)
        res["FWHM_approx"] = float(FWHM_approx)
    
    elif model_name == "K profile" and len(a) >= 7 and "fit_function_draw" in res:
        def area_of_line(aa: np.ndarray) -> float:
            x_area = np.linspace(float(np.min(x)), float(np.max(x)), 8000)
            y_area = res["fit_function_draw"](aa, x_area, np.array([], dtype=int), np.array([], dtype=float))
            return float(np.trapezoid(y_area - aa[0], x_area))

        # Povrsina kao i do sada: iz najboljeg fita
        area = area_of_line(a)

        fixed = set(indx_fix.tolist())

        sigma2 = 0.0
        for i in range(1, 7):
            if i in fixed:
                continue
            if not np.isfinite(a[i]) or not np.isfinite(da[i]):
                continue

            h = 1e-3 * max(1.0, abs(a[i]))

            aa_p = a.copy()
            aa_m = a.copy()
            aa_p[i] = a[i] + h
            aa_m[i] = a[i] - h

            # preskoci nefizicke tacke za sirine
            if i in (3, 4) and (aa_p[i] <= 0.0 or aa_m[i] <= 0.0):
                continue

            dA_dpi = (area_of_line(aa_p) - area_of_line(aa_m)) / (2.0 * h)
            sigma2 += (dA_dpi ** 2) * (da[i] ** 2)

        # Monte Carlo greska povrsine
        # np.random.seed(137)
        # size = 2000

        # a0_mc = np.random.normal(loc=a[0], scale=da[0], size=size)
        # a1_mc = np.random.normal(loc=a[1], scale=da[1], size=size)
        # a2_mc = np.random.normal(loc=a[2], scale=da[2], size=size)
        # a3_mc = np.random.normal(loc=a[3], scale=da[3], size=size)
        # a4_mc = np.random.normal(loc=a[4], scale=da[4], size=size)
        # a5_mc = np.random.normal(loc=a[5], scale=da[5], size=size)
        # if not np.isfinite(a[6]) or not np.isfinite(da[6]):
        #     a6_mc = np.full(size, a[6], dtype=float)
        # else:
        #     a6_mc = np.random.normal(loc=a[6], scale=da[6], size=size)

        # fixed = set(indx_fix.tolist())
        # if 0 in fixed:
        #     a0_mc[:] = a[0]
        # if 1 in fixed:
        #     a1_mc[:] = a[1]
        # if 2 in fixed:
        #     a2_mc[:] = a[2]
        # if 3 in fixed:
        #     a3_mc[:] = a[3]
        # if 4 in fixed:
        #     a4_mc[:] = a[4]
        # if 5 in fixed:
        #     a5_mc[:] = a[5]
        # if 6 in fixed:
        #     a6_mc[:] = a[6]

        # mask = (
        #     np.isfinite(a0_mc) & np.isfinite(a1_mc) & np.isfinite(a2_mc) &
        #     np.isfinite(a3_mc) & np.isfinite(a4_mc) & np.isfinite(a5_mc) &
        #     np.isfinite(a6_mc)
        # )

        # # fizicki smisleni uslovi
        # mask &= (a3_mc > 0.0)   # We > 0
        # mask &= (a4_mc > 0.0)   # WG > 0
        # mask &= (a5_mc >= 0.0)  # A >= 0

        # a0_mc = a0_mc[mask]
        # a1_mc = a1_mc[mask]
        # a2_mc = a2_mc[mask]
        # a3_mc = a3_mc[mask]
        # a4_mc = a4_mc[mask]
        # a5_mc = a5_mc[mask]
        # a6_mc = a6_mc[mask]

        # if len(a0_mc) == 0:
        #     area_std = np.nan
        # else:
        #     areas_mc = np.empty(len(a0_mc), dtype=float)

        #     for i in range(len(a0_mc)):
        #         a_mc = np.array([
        #             a0_mc[i], a1_mc[i], a2_mc[i], a3_mc[i],
        #             a4_mc[i], a5_mc[i], a6_mc[i]
        #         ], dtype=float)
        #         areas_mc[i] = area_of_line(a_mc)

        #     area_std = np.std(areas_mc, ddof=1) if len(areas_mc) > 1 else 0.0

        res["area"] = float(area)
        res["delta_area"] = float(sigma2)

        def _k_model_for_fwhm(x_vals, aa):
            return res["fit_function_draw"](
                aa,
                x_vals,
                np.array([], dtype=int),
                np.array([], dtype=float),
            )

        FWHM, left_width, right_width, peak_shift, y_peak, x_peak = _calc_fwhm_generic(
            np.min(x), np.max(x),
            _k_model_for_fwhm,
            a,
            center_index=2
        )

        res["FWHM"] = float(FWHM)
        res["left_width"] = float(left_width)
        res["right_width"] = float(right_width)
        res["peak_shift"] = float(peak_shift)
        res["y_peak"] = float(y_peak)
        res["x_peak"] = float(x_peak)

    elif model_name == "j profile" and len(a) >= 6 and "fit_function_draw" in res:
        # Numeric area (baseline-subtracted) + numeric error propagation from Delta_a.
        def area_of_line(aa: np.ndarray) -> float:
            x_area = np.linspace(float(np.min(x)), float(np.max(x)), 8000)
            y_area = res["fit_function_draw"](aa, x_area, np.array([], dtype=int), np.array([], dtype=float))
            return float(np.trapezoid(y_area - aa[0], x_area))

        area = area_of_line(a)

        fixed = set(indx_fix.tolist())

        sigma2 = 0.0
        for i in range(1, 6):
            if i in fixed:
                continue
            if not np.isfinite(a[i]) or not np.isfinite(da[i]):
                continue

            h = 1e-3 * max(1.0, abs(a[i]))

            aa_p = a.copy()
            aa_m = a.copy()
            aa_p[i] = a[i] + h
            aa_m[i] = a[i] - h

            # preskoci nefizicke tacke za sirine
            if i == 3 and (aa_p[i] <= 0.0 or aa_m[i] <= 0.0):
                continue

            dA_dpi = (area_of_line(aa_p) - area_of_line(aa_m)) / (2.0 * h)
            sigma2 += (dA_dpi ** 2) * (da[i] ** 2)

        res["area"] = float(area)
        res["delta_area"] = float(np.sqrt(sigma2))

        def _j_model_for_fwhm(x_vals, aa):
            return res["fit_function_draw"](
                aa,
                x_vals,
                np.array([], dtype=int),
                np.array([], dtype=float),
            )

        FWHM, left_width, right_width, peak_shift, y_peak, x_peak = _calc_fwhm_generic(
            np.min(x), np.max(x),
            _j_model_for_fwhm,
            a,
            center_index=2
        )

        res["FWHM"] = float(FWHM)
        res["left_width"] = float(left_width)
        res["right_width"] = float(right_width)
        res["peak_shift"] = float(peak_shift)
        res["y_peak"] = float(y_peak)
        res["x_peak"] = float(x_peak)

    # store last fit for report
    self.last_fit_result = res
    self.last_fit_model = model_name
    self.last_fit_npoints = len(x)
    self.last_fit_params = params
    # save fit parameters
    _save_best_fit_parameters_txt(self)

    # 5) draw
    a = res["a"]
    n_points, fit_color = _get_draw_settings(self)
    x_draw = np.linspace(float(np.min(x)), float(np.max(x)), n_points)

    if "fit_function_draw" in res:
        # K-profile (and any model that returns a draw function)
        y_draw = res["fit_function_draw"](
            a,
            x_draw,
            np.array([], dtype=int),
            np.array([], dtype=float),
        )
    else:
        # classic models (Gaussian/Lorentz)
        if y_model_func is None:
            raise RuntimeError("No draw function returned from engine, and y_model_func is None.")
        y_draw = y_model_func(x_draw, *a)

    self.last_fit_curve_x = np.array(x_draw, copy=True)
    self.last_fit_curve_y = np.array(y_draw, copy=True)


    # draw fit and keep it (do NOT remove previous)
    line, = self.canvas.ax.plot(
        x_draw, y_draw,
        color=fit_color,
        linestyle="-",
        linewidth=1.2,
        zorder=5
    )
    self._fit_lines.append(line)

    self.canvas.draw_idle()


# -------------------------
# Fit actions
# -------------------------
def _poly_y(x, a):
    return np.polyval(np.asarray(a)[::-1], x)

def run_poly_fit(self, checked=False):
    # 1) ensure we have selected points (RED)
    x = getattr(self, "x_fit", None)
    y = getattr(self, "y_fit", None)
    dy = getattr(self, "dy_fit", None)

    if x is None or y is None or dy is None or len(x) == 0:
        QMessageBox.warning(self, "Poly Fit",
                            "No fitting points selected.\nUse the line selection tool first.")
        return

    # 2) degree
    try:
        deg = int(self.ui.poly_degree_combo.currentText().strip())
    except Exception:
        deg = 1

    # 3) start params = ones
    a_start = np.ones(deg + 1, dtype=float)

    # 4) settings
    try:
        tol, iterations = _get_fit_settings(self)  # already in this file :contentReference[oaicite:5]{index=5}
    except Exception as e:
        QMessageBox.warning(self, "Poly Fit", str(e))
        return

    # 5) fit
    if not hasattr(self, "fit_engine") or self.fit_engine is None:
        self.fit_engine = FitEngine()

    try:
        res = self.fit_engine.fit_ml(
            model_name="Polynomial",
            x=x, y=y, dy=dy,
            a_start=a_start,
            Lambda=0.001,
            tol=tol,
            iterations=iterations,
            indx_fix=np.array([], dtype=int),
            value_fix=np.array([], dtype=float),
        )
    except Exception as e:
        QMessageBox.critical(self, "Poly Fit", f"Fit failed:\n{e}")
        return

    # 6) store for report (params=None => a[i] lines) :contentReference[oaicite:6]{index=6}
    self.last_fit_result = res
    self.last_fit_model = f"Polynomial (deg {deg})"
    self.last_fit_npoints = len(x)
    self.last_fit_params = None

    _save_best_fit_parameters_txt(self)

    # 7) draw (same style as other fits)
    a = res["a"]
    n_points, fit_color = _get_draw_settings(self)  # :contentReference[oaicite:7]{index=7}
    x_draw = np.linspace(float(np.min(x)), float(np.max(x)), n_points)
    y_draw = _poly_y(x_draw, a)

    self.last_fit_curve_x = np.array(x_draw, copy=True)
    self.last_fit_curve_y = np.array(y_draw, copy=True)

    if getattr(self, "_fit_line", None) is not None:
        try:
            self._fit_line.remove()
        except Exception:
            pass
        self._fit_line = None

    (self._fit_line,) = self.canvas.ax.plot(
        x_draw, y_draw,
        color=fit_color,
        linestyle="-",
        linewidth=1.2,
        zorder=5,
    )
    self.canvas.draw_idle()


def run_gaussian_fit(self, checked=False):
    params = [
        ParamSpec("Base line (a0)", self.ui.init_Base_entry,
                  self.ui.FixBase_check, self.ui.EnterFixBase_entry),
        ParamSpec("Height (a1)", self.ui.init_Height_entry,
                  self.ui.FixHeight_check, self.ui.EnterFixHeight_entry),
        ParamSpec("Center (a2)", self.ui.init_Center_entry,
                  self.ui.FixCenter_check, self.ui.EnterFixCenter_entry),
        ParamSpec("WG (a3)", self.ui.init_GaussWidth_entry,
                  self.ui.FixGaussWidth_check, self.ui.EnterFixGaussWidth_entry),
    ]

    _run_fit(self, model_name="Gaussian", y_model_func=_gaussian_y, params=params)


def run_lorentz_fit(self, checked=False):
    params = [
        ParamSpec("Base line (a0)", self.ui.init_Base_entry,
                  self.ui.FixBase_check, self.ui.EnterFixBase_entry),
        ParamSpec("Height (a1)", self.ui.init_Height_entry,
                  self.ui.FixHeight_check, self.ui.EnterFixHeight_entry),
        ParamSpec("Center (a2)", self.ui.init_Center_entry,
                  self.ui.FixCenter_check, self.ui.EnterFixCenter_entry),
        ParamSpec("WL (a3)", self.ui.init_ElectWidth_entry,
                  self.ui.FixElectronWidth_check, self.ui.EnterFixElecWidth_entry),
    ]

    _run_fit(self, model_name="Lorentzian", y_model_func=_lorentzian_y, params=params)

def run_voigt_fit(self, checked=False):
    """Voigt fit: a = [base, height, center, FWHM_L, FWHM_G].

    UI mapping:
      - Lorentz width uses the existing Electron width widgets
      - Gaussian width uses the existing Gaussian width widgets
    """
    params = [
        ParamSpec("Base line (a0)", self.ui.init_Base_entry,
                  self.ui.FixBase_check, self.ui.EnterFixBase_entry),
        ParamSpec("Height (a1)", self.ui.init_Height_entry,
                  self.ui.FixHeight_check, self.ui.EnterFixHeight_entry),
        ParamSpec("Center (a2)", self.ui.init_Center_entry,
                  self.ui.FixCenter_check, self.ui.EnterFixCenter_entry),
        ParamSpec("WL (a3)", self.ui.init_ElectWidth_entry,
                  self.ui.FixElectronWidth_check, self.ui.EnterFixElecWidth_entry),
        ParamSpec("WG (a4)", self.ui.init_GaussWidth_entry,
                  self.ui.FixGaussWidth_check, self.ui.EnterFixGaussWidth_entry),
    ]

    _run_fit(self, model_name="Voigt", y_model_func=_voigt_y, params=params)

def run_k_profile_fit(self, checked=False):
    params = [
        ParamSpec("Base line (a0)", self.ui.init_Base_entry,
                  self.ui.FixBase_check, self.ui.EnterFixBase_entry),
        ParamSpec("Height_unshift (a1)", self.ui.init_Height_entry,
                  self.ui.FixHeight_check, self.ui.EnterFixHeight_entry),
        ParamSpec("Center_unshift (a2)", self.ui.init_Center_entry,
                  self.ui.FixCenter_check, self.ui.EnterFixCenter_entry),
        ParamSpec("We (a3)", self.ui.init_ElectWidth_entry,
                  self.ui.FixElectronWidth_check, self.ui.EnterFixElecWidth_entry),
        ParamSpec("WG (a4)", self.ui.init_GaussWidth_entry,
                  self.ui.FixGaussWidth_check, self.ui.EnterFixGaussWidth_entry),
        ParamSpec("A (a5)", self.ui.init_A_entry,
                  self.ui.FixA_check, self.ui.EnterFixA_entry),
        ParamSpec("R", self.ui.init_R_entry,
                  self.ui.FixR_check, self.ui.EnterFixR_entry),
    ]
    if self.ui.Charged_point.isChecked():
        set_emitter_K("charged")
    else:
        set_emitter_K("neutral")

    # NOTE: ovde NE radimo R->u. FitEngine to već radi za K profile.
    _run_fit(self, model_name="K profile", y_model_func=None, params=params)

def run_j_profile_fit(self, checked=False):
    params = [
        ParamSpec("Base line (a0)", self.ui.init_Base_entry,
                  self.ui.FixBase_check, self.ui.EnterFixBase_entry),
        ParamSpec("Height_unshif (a1)", self.ui.init_Height_entry,
                  self.ui.FixHeight_check, self.ui.EnterFixHeight_entry),
        ParamSpec("Center_unshif (a2)", self.ui.init_Center_entry,
                  self.ui.FixCenter_check, self.ui.EnterFixCenter_entry),
        ParamSpec("We (a3)", self.ui.init_ElectWidth_entry,
                  self.ui.FixElectronWidth_check, self.ui.EnterFixElecWidth_entry),
        ParamSpec("A (a4)", self.ui.init_A_entry,
                  self.ui.FixA_check, self.ui.EnterFixA_entry),
        ParamSpec("R", self.ui.init_R_entry,
                  self.ui.FixR_check, self.ui.EnterFixR_entry),
    ]
    if self.ui.Charged_point.isChecked():
        set_emitter_j("charged")
    else:
        set_emitter_j("neutral")

    # NOTE: ovde NE radimo R->u. FitEngine to već radi za K profile.
    _run_fit(self, model_name="j profile", y_model_func=None, params=params)


# -------------------------
# Fit Report
# -------------------------
def show_fit_report(self):
    res = getattr(self, "last_fit_result", None)
    if res is None:
        QMessageBox.information(self, "Fit Report", "No fit has been performed yet.")
        return

    model = getattr(self, "last_fit_model", "Fit")
    params = getattr(self, "last_fit_params", None)

    a = res["a"]
    da = res["Delta_a"]
    chi2 = res.get("chi2", np.nan)
    red = res.get("red_chi2", np.nan)
    iters = res.get("iters", "")
    r2 = res.get("r2", np.nan)
    weighting = res.get("weighting", 0)
    npts = getattr(self, "last_fit_npoints", "")

    def smart_format(x, threshold_l=1e-3, threshold_r=1e4, sig=3):
        # if abs(x) < threshold_l:
        return format(x, f".{sig}e")
        # elif abs(x) > threshold_r:
        #     return format(x, f".{sig}e")
        # else:
        #     return format(x, f".{sig}g")
        
    def smart_format_errors(x, threshold_l=1e-3, threshold_r=1e4, sig=1):
        # if abs(x) < threshold_l:
        return format(x, f".{sig}e")
        # elif abs(x) > threshold_r:
        #     return format(x, f".{sig}e")
        # else:
        #     return format(x, f".{sig}g")

    header = f"{model} {'NON-WEIGHTED' if weighting == 0 else 'WEIGHTED'} FIT REPORT"

    # param lines
    if params is None:
        # param_lines = [f"  a[{i}]: {smart_format(a[i])} ± {smart_format_errors(da[i])}" for i in range(len(a))]
        param_lines = [f"a[{i}]: {a[i]:.5e} ± {da[i]:.1e}" if i == 2 
                       else f"a[{i}]: {smart_format(a[i])} ± {smart_format_errors(da[i])}" 
                       for i in range(len(a))]
    else:
        # param_lines = [f"  {p.name}: {smart_format(a[i])} ± {smart_format_errors(da[i])}"
        #                for i, p in enumerate(params)]
        
        param_lines = [f"  {p.name}: {a[i]:.5e} ± {da[i]:.1e}" if i == 2 
                       else f"  {p.name}: {smart_format(a[i])} ± {smart_format_errors(da[i])}" 
                       for i, p in enumerate(params)]


    # ---- K profile extras: show R instead of u, plus sign and area
    if model == "K profile" and len(a) >= 7:
        u = a[6]
        du = da[6]

        if np.isneginf(u):
            R = 0.0
            dR = 0.0
        else:
            expm = np.exp(-u)
            R = 0.8 / (1.0 + expm)
            dR_du = 0.8 * expm / (1.0 + expm) ** 2
            dR = abs(dR_du) * du  # bez kovarijanse

        if params is not None and len(params) >= 7:
            param_lines[6] = f"  {params[6].name}: {smart_format(R)} ± {smart_format_errors(dR)}"
        else:
            param_lines[6] = f"  a[6] (R): {smart_format(R)} ± {smart_format_errors(dR)}"


        if np.isfinite(res.get("left_width")) and np.isfinite(res.get("right_width")) or np.isclose(a[5], 0.0, atol=1e-14):
            if np.isclose(res["left_width"], res["right_width"], rtol=1e-3) or np.isclose(a[5], 0.0, atol=1e-14):
                param_lines.append("  Skewness: Fit is symmetric")
            else:
                if res["right_width"] > res["left_width"]:
                    param_lines.append("  Skewness: Positive")
                else:
                    param_lines.append("  Skewness: Negative")



    # ---- j profile extras: show R instead of u
    if model == "j profile" and len(a) >= 6:
        u = a[5]
        du = da[5]

        if np.isneginf(u):
            R = 0.0
            dR = 0.0
        elif np.isposinf(u):
            R = 0.8
            dR = 0.0
        else:
            expm = np.exp(-u)
            R = 0.8 / (1.0 + expm)
            dR_du = 0.8 * expm / (1.0 + expm) ** 2
            dR = abs(dR_du) * du

        if params is not None and len(params) >= 6:
            param_lines[5] = f"  {params[5].name}: {smart_format(R)} ± {smart_format_errors(dR)}"
        else:
            param_lines[5] = f"  a[5] (R): {smart_format(R)} ± {smart_format_errors(dR)}"


        if np.isfinite(res.get("left_width")) and np.isfinite(res.get("right_width")):
            if np.isclose(res["left_width"], res["right_width"], rtol=1e-3) or np.isclose(a[4], 0.0, atol=1e-14):
                param_lines.append("  Skewness: Fit is symmetric")
            else:
                if res["right_width"] > res["left_width"]:
                    param_lines.append("  Skewness: Positive")
                else:
                    param_lines.append("  Skewness: Negative")


    param_lines.append("")

    area = res.get("area", None)
    darea = res.get("delta_area", None)

    if area is not None:
        param_lines.append(f"  Area: {smart_format(area)} ± {smart_format_errors(darea)}")

    # ---- FWHM ----
    fwhm = res.get("FWHM", None)
    fwhm_approx = res.get("FWHM_approx", None)

    # if (fwhm is not None and np.isfinite(fwhm)) or (fwhm_approx is not None and np.isfinite(fwhm_approx)):
    #     param_lines.append("")
    #     param_lines.append("  --- Width parameters ---")

    if fwhm is not None and np.isfinite(fwhm):
        param_lines.append(f"  FWHM_calc: {smart_format(fwhm)}")

    if model == "Voigt" and fwhm_approx is not None and np.isfinite(fwhm_approx):
        param_lines.append(f"  FWHM_analy: {smart_format(fwhm_approx)} (approx. formula)") # Here the approximation formula was used.
 

    # ---- Asymmetric profiles (K and j) ----
    if model in ("K profile", "j profile"):

        lw = res.get("left_width", None)
        rw = res.get("right_width", None)
        ps = res.get("peak_shift", None)
        yp = res.get("y_peak", None)
        xp = res.get("x_peak", None)

        if xp is not None and np.isfinite(xp):
            param_lines.append(f"  x_max: {xp:.5e}")

        if yp is not None and np.isfinite(yp):
            param_lines.append(f"  y_max: {smart_format(yp)}")

        if lw is not None and np.isfinite(lw):
            param_lines.append(f"  Left half-width:  {smart_format(lw)}")

        if rw is not None and np.isfinite(rw):
            param_lines.append(f"  Right half-width: {smart_format(rw)}")

        # if ps is not None and np.isfinite(ps):
        #     param_lines.append(f"  Peak shift:       {smart_format(ps)}")


    report_text = "\n".join(
        [header, ""]
        + param_lines
        + [
            "",
            "Statistics:",
            f"  Number of fitting points: {npts}",
            f"  Chi-Square: {smart_format(chi2)}",
            f"  Reduced Chi-Square: {smart_format(red)}",
            f"  Number of iterations: {iters}",
            # f"  R^2: {smart_format(r2)}",
        ]
    )

    # if not hasattr(self, "_fit_report_window") or self._fit_report_window is None:
    #     self._fit_report_window = FitReportWindow(self)

    # self._fit_report_window.set_report_text(report_text)
    # self._fit_report_window.show()
    # self._fit_report_window.raise_()
    # self._fit_report_window.activateWindow()

        # ---- open custom report window instead of QMessageBox ----
    if self._fit_report_window is None:
        self._fit_report_window = FitReportWindow(self)

    # header text
    model_name = getattr(self, "last_fit_model", "Fit")
    npts = getattr(self, "last_fit_npoints", 0)

    res = getattr(self, "last_fit_result", {})
    iterations = res.get("iters", "N/A")

    method_text = (
        f"Levenberg-Marquardt Method\n"
        f"Model: {model_name}\n"
    )

    from datetime import datetime
    now = datetime.now()
    time_text = (
        f"Date: {now:%m-%d-%Y}\n"
        f"Time: {now:%H:%M:%S}"
    )

    self._fit_report_window.set_header_info(method_text, time_text)
    self._fit_report_window.set_report_text(report_text)

    # plot selected fit points + fitted curve
    x_data = getattr(self, "x_fit", None)
    y_data = getattr(self, "y_fit", None)
    x_curve = getattr(self, "last_fit_curve_x", None)
    y_curve = getattr(self, "last_fit_curve_y", None)
    dy_data = getattr(self, "dy_fit", None)

    self._fit_report_window.plot_fit(
        x_data,
        y_data,
        dy_data,
        x_curve,
        y_curve,
        fit_params=a,
        model_name=model_name
    )

    self._fit_report_window.show()
    self._fit_report_window.raise_()
    self._fit_report_window.activateWindow()


# -------------------------
# Reset fit
# -------------------------
def replot_reset(self):
    """Remove previously drawn fit curve and forget last fit result."""
    if getattr(self, "_fit_line", None) is not None:
        try:
            self._fit_line.remove()
        except Exception:
            pass
        self._fit_line = None

    self.last_fit_result = None
    self.last_fit_model = None
    self.last_fit_npoints = None
    self.last_fit_params = None

    try:
        self.canvas.draw_idle()
    except Exception:
        pass

    if hasattr(self, "_fit_lines"):
        for ln in self._fit_lines:
            try:
                ln.remove()
            except Exception:
                pass
        self._fit_lines = []
    self._fit_line = None
    self.canvas.draw_idle()

def save_fit_data_as(self):
    """
    Save the drawn fit curve points (x_draw, y_draw)
    as a tab-delimited .txt file.
    """
    from PyQt5.QtWidgets import QFileDialog, QMessageBox

    x_draw = getattr(self, "last_fit_curve_x", None)
    y_draw = getattr(self, "last_fit_curve_y", None)

    if x_draw is None or y_draw is None or len(x_draw) == 0:
        QMessageBox.information(
            self,
            "Save Fit Data",
            "No fit curve available.\nRun a fit first."
        )
        return

    file_path, _ = QFileDialog.getSaveFileName(
        self,
        "Save Fit Data As...",
        "fit_curve.txt",
        "Text files (*.txt);;All files (*)"
    )

    if not file_path:
        return

    if not file_path.lower().endswith(".txt"):
        file_path += ".txt"

    try:
        data = np.column_stack([x_draw, y_draw])
        # header = "x\ty_fit"
        np.savetxt(file_path, data, delimiter="\t", comments="", fmt="%.6f")
    except Exception as e:
        QMessageBox.critical(self, "Save Fit Data", f"Failed to save file:\n{e}")
        return

    QMessageBox.information(self, "Save Fit Data", f"Saved:\n{file_path}")

def save_fitted_points_as(self):
    """
    Save the actually fitted experimental points (x_fit, y_fit, optionally dy_fit)
    as a tab-delimited .txt file.
    """
    from PyQt5.QtWidgets import QFileDialog, QMessageBox
    import numpy as np

    x_fit = getattr(self, "x_fit", None)
    y_fit = getattr(self, "y_fit", None)
    dy_fit = getattr(self, "dy_fit", None)

    if x_fit is None or y_fit is None or len(x_fit) == 0:
        QMessageBox.information(
            self,
            "Save Fitted Points",
            "No fitted points available.\nSelect fitting points and run a fit first."
        )
        return

    file_path, _ = QFileDialog.getSaveFileName(
        self,
        "Save Fitted Points As...",
        "fitted_points.txt",
        "Text files (*.txt);;All files (*)"
    )

    if not file_path:
        return

    if not file_path.lower().endswith(".txt"):
        file_path += ".txt"

    try:
        use_dy = False
        dy_arr = None

        if dy_fit is not None:
            dy_arr = np.asarray(dy_fit, dtype=float)

            if (
                dy_arr.size == len(x_fit)
                and np.all(np.isfinite(dy_arr))
                and np.any(dy_arr > 0.0)
                and not np.allclose(dy_arr, 1.0)
            ):
                use_dy = True

        if use_dy:
            data = np.column_stack([x_fit, y_fit, dy_arr])
            # header = "x\ty\tdy"
        else:
            data = np.column_stack([x_fit, y_fit])
            # header = "x\ty"

        np.savetxt(
            file_path,
            data,
            delimiter="\t",
            # header=header,
            comments="",
            fmt="%.6f"
        )

    except Exception as e:
        QMessageBox.critical(self, "Save Fitted Points", f"Failed to save file:\n{e}")
        return

    QMessageBox.information(self, "Save Fitted Points", f"Saved:\n{file_path}")