import numpy as np
from dataclasses import dataclass
from typing import Callable, Any, Dict, List, Protocol

@dataclass(frozen=True)
class FitPackage:
    fit_function: Callable[..., Any]
    hess_matrix: Callable[..., Any]
    chi_square: Callable[..., Any]
    calc_coeff_correction: Callable[..., Any]
    weighting: int

class FitModel(Protocol):
    name: str
    def build(self, x: np.ndarray, y: np.ndarray, dy: np.ndarray) -> FitPackage: ...

class PolynomialModel:
    name = "Polynomial"
    def build(self, x, y, dy) -> FitPackage:
        from app.models.NonLinear_Algorith_PolyFit import Poly_Fit_Nonlinear
        Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting = Poly_Fit_Nonlinear(x, y, dy)
        return FitPackage(Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting)

class GaussianModel: # it takes Gauss_Fit_Func function
    name = "Gaussian"
    def build(self, x, y, dy) -> FitPackage:
        from app.models.Gaussian_Fit import Gauss_Fit_Func
        Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting = Gauss_Fit_Func(x, y, dy)
        return FitPackage(Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting)
    
class LorentzModel:
    name = "Lorentzian"
    def build(self, x, y, dy) -> FitPackage:
        from app.models.Lorentz_Fit import Lorentz_Fit_Func
        Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting = Lorentz_Fit_Func(x, y, dy)
        return FitPackage(Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting)
    
class VoigtModel:
    name = "Voigt"
    def build(self, x, y, dy) -> FitPackage:
        from app.models.Voigt_Fit import Voigt_Fit_Func
        Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting = Voigt_Fit_Func(x, y, dy)
        return FitPackage(Fit_Function, hess_matrix, chi_square, calc_coeff_correction, weighting)
    
class KProfileModel:
    name = "K profile"
    def build(self, x, y, dy):
        from app.models.K_profile_fit_advanced import K_profile_Fit_Function
        model_minus, model_plus = K_profile_Fit_Function(x, y, dy)

        minus_pkg = FitPackage(*model_minus)
        plus_pkg  = FitPackage(*model_plus)
        return {"minus": minus_pkg, "plus": plus_pkg}
    

class jProfileModel:
    name = "j profile"
    def build(self, x, y, dy):
        from app.models.j_profile_fit_advanced import j_profile_Fit_Function
        model_minus, model_plus = j_profile_Fit_Function(x, y, dy)

        minus_pkg = FitPackage(*model_minus)
        plus_pkg  = FitPackage(*model_plus)
        return {"minus": minus_pkg, "plus": plus_pkg}


class FitRegistry:
    _models: Dict[str, FitModel] = {}
    @classmethod
    def register(cls, model: FitModel) -> None:
        cls._models[model.name] = model
    @classmethod
    def get(cls, name: str) -> FitModel:
        return cls._models[name]
    @classmethod
    def available(cls) -> List[str]:
        return sorted(cls._models.keys())

FitRegistry.register(PolynomialModel())
FitRegistry.register(GaussianModel())
FitRegistry.register(LorentzModel())
FitRegistry.register(VoigtModel())
FitRegistry.register(KProfileModel())
FitRegistry.register(jProfileModel())
