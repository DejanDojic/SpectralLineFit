import numpy as np

from app.fit_models import FitRegistry, FitPackage
from app.vendor.Routine.Fit_Routine.Marquardt_Levenberg_Routine import Marquardt_Levenberg


class FitEngine:
    """Wrapper around the Marquardt–Levenberg routine (classic models only).

    This engine intentionally does NOT support K-profile.
    If a model returns a dict package (your K-profile does), we raise an error.
    """

    def fit_ml(
        self,
        model_name: str,
        x: np.ndarray,
        y: np.ndarray,
        dy: np.ndarray,
        a_start: np.ndarray,
        Lambda: float = 0.001,
        tol: float = 1e-4,
        iterations: int = 200,
        indx_fix: np.ndarray | None = None,
        value_fix: np.ndarray | None = None,
    ) -> dict:

        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        dy = np.asarray(dy, dtype=float)
        a_start = np.asarray(a_start, dtype=float)

        if x.ndim != 1 or y.ndim != 1 or dy.ndim != 1:
            raise ValueError("x, y, dy must be 1D arrays.")
        if not (len(x) == len(y) == len(dy)):
            raise ValueError("x, y, dy must have the same length.")
        if len(x) < 4:
            raise ValueError("Not enough points for fitting (need at least 4).")
        if np.any(dy <= 0):
            raise ValueError("dy must be > 0 (no zeros/negatives).")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(np.isfinite(dy))):
            raise ValueError("x, y, dy must be finite.")

        if indx_fix is None:
            indx_fix = np.array([], dtype=int)
        else:
            indx_fix = np.asarray(indx_fix, dtype=int)

        if value_fix is None:
            value_fix = np.array([], dtype=float)
        else:
            value_fix = np.asarray(value_fix, dtype=float)

        if len(indx_fix) != len(value_fix):
            raise ValueError("indx_fix and value_fix must have the same length.")

        model = FitRegistry.get(model_name)
        pkg = model.build(x, y, dy)

                # --- K profile special case ---
                # --- K / j profile special case (models with two signs) ---
        if isinstance(pkg, dict):
            candidates = []
            errors = []

            for key, subpkg in pkg.items():
                try:
                    a0 = np.array(a_start, copy=True)
                    a, Delta_a_free, chi2, red_chi2, iters_done = Marquardt_Levenberg(
                        x, y, dy,
                        subpkg.fit_function, a0, float(Lambda),
                        subpkg.hess_matrix, subpkg.chi_square, subpkg.calc_coeff_correction,
                        float(tol), int(iterations),
                        int(subpkg.weighting), indx_fix, value_fix
                    )

                    # Expand Delta_a to full length
                    Delta_a_full = np.zeros(len(a), dtype=float)
                    mask_free = ~np.isin(np.arange(len(a)), indx_fix)
                    Delta_a_full[mask_free] = np.asarray(Delta_a_free, dtype=float)

                    # R^2
                    stdev_y = float(np.sum((y - np.mean(y)) ** 2))
                    r2 = float(1.0 - chi2 / stdev_y) if stdev_y != 0.0 else float("nan")

                    candidates.append({
                        "key": key,
                        "a": np.asarray(a, dtype=float),
                        "Delta_a": Delta_a_full,
                        "chi2": float(chi2),
                        "red_chi2": float(red_chi2),
                        "iters": int(iters_done),
                        "weighting": int(subpkg.weighting),
                        "r2": r2,
                        "fit_function_draw": subpkg.fit_function,
                    })

                except Exception as e:
                    errors.append((key, repr(e)))
                    continue

            # No successful sign at all
            if not candidates:
                raise RuntimeError(f"{model_name} fit failed for both signs (+ and -).")

            # Choose the best successful sign
            best = min(candidates, key=lambda d: d["red_chi2"])

            # Convergence warning/error
            if best["iters"] >= int(iterations):
                raise RuntimeError(
                    f"{model_name} fit did not converge after {iterations} iterations."
                )

            best["k_sign"] = best.pop("key")
            best["indx_fix"] = indx_fix
            best["value_fix"] = value_fix
            return best
    

        a0 = np.array(a_start, copy=True)

        a, Delta_a_free, chi2, red_chi2, iters_done = Marquardt_Levenberg(
            x, y, dy,
            pkg.fit_function, a0, float(Lambda),
            pkg.hess_matrix, pkg.chi_square, pkg.calc_coeff_correction,
            float(tol), int(iterations),
            int(pkg.weighting), indx_fix, value_fix
        )


        # Expand Delta_a to full length (fixed params -> 0 here)
        Delta_a_full = np.zeros(len(a), dtype=float)
        mask_free = ~np.isin(np.arange(len(a)), indx_fix)
        Delta_a_full[mask_free] = np.asarray(Delta_a_free, dtype=float)

        # R^2
        stdev_y = float(np.sum((y - np.mean(y)) ** 2))
        r2 = float(1.0 - chi2 / stdev_y) if stdev_y != 0.0 else float("nan")

        return {
            "a": np.asarray(a, dtype=float),
            "Delta_a": Delta_a_full,
            "chi2": float(chi2),
            "red_chi2": float(red_chi2),
            "iters": int(iters_done),
            "weighting": int(pkg.weighting),
            "r2": r2,
            "indx_fix": indx_fix,
            "value_fix": value_fix,
        }