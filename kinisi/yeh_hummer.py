"""
Implementation of the Yeh-Hummer finite-size correction for diffusion coefficients
from molecular dynamics simulations with periodic boundary conditions.

Based on: Yeh & Hummer, J. Phys. Chem. B 2004, 108, 15873-15879
"""

# Copyright (c) kinisi developers.
# Distributed under the terms of the MIT License
# author: Fabian Zills (pythonfz)

import warnings

import numpy as np
import scipp as sc
import scipp.constants as const
from scipy.optimize import curve_fit, lsq_linear, minimize
from scipy.stats import uniform

from kinisi import __version__
from kinisi.fitting import FittingBase
from kinisi.samples import Samples

from .due import BibTeX, due


@due.dcite(
    BibTeX("""@article{yeh2004system,
      author = {Yeh, In-Chul and Hummer, Gerhard},
      title = {System-Size Dependence of Diffusion Coefficients and Viscosities from Molecular Dynamics Simulations with Periodic Boundary Conditions},
      journal = {The Journal of Physical Chemistry B},
      volume = {108},
      number = {40},
      pages = {15873--15879},
      year = {2004},
      doi = {10.1021/jp0477147}
    }"""),
    path='kinisi.yeh_hummer.YehHummer',
    description='Yeh-Hummer finite-size correction.',
    version=__version__,
)
class YehHummer(FittingBase):
    """
    Apply Yeh-Hummer finite-size corrections to diffusion coefficients from MD simulations
    with periodic boundary conditions.

    The Yeh-Hummer correction formula is:
    D_PBC = D_0 - (k_B * T * xi) / (6 * pi * eta * L)

    Internally, fitting is performed in (D_0, slope) space where the model is linear,
    then slope is converted to viscosity for output.

    :param diffusion: sc.DataArray with diffusion coefficients and box_length coordinate
    :param temperature: Temperature of the simulations, as a scipp scalar.
    :param priors: Optional priors for the [D_0, slope] parameters as frozen scipy.stats distributions,
        where slope = (k_B * T * xi) / (6 * pi * eta) and both are in the units of the data, i.e., D_0 in the
        diffusion unit and slope in the diffusion unit multiplied by the box_length unit. Defaults to
        D_0 uniform on [0.8, 5.0] * max(D) and slope uniform on the range given by viscosities of 1e-5 to 1e1 Pa*s.
    """

    def __init__(self, diffusion, temperature: sc.Variable, priors=None):
        self.diffusion = diffusion

        # Extract box lengths from coordinates
        self.box_lengths = diffusion.coords['box_length']
        self.temperature = temperature

        # Constants
        self.xi_cubic = 2.837297  # Ewald constant for cubic boxes

        # Slope has units of [diffusion] * [length] = cm^2/s * Å
        self._slope_unit = diffusion.unit * self.box_lengths.unit

        # Set up parameters for fitting - use (D_0, slope) for linear model
        parameter_names = ('D_0', 'slope')
        parameter_units = (diffusion.unit, self._slope_unit)

        # Compute priors: use provided or defaults
        if priors is None:
            D_max = np.max(diffusion.values)
            # scipy's uniform takes (loc, scale), so this is the range [0.8, 5.0] * D_max
            D_prior = uniform(loc=D_max * 0.8, scale=D_max * 4.2)
            visc_lower, visc_upper = 1e-5 * sc.Unit('Pa*s'), 1e1 * sc.Unit('Pa*s')

            # Higher viscosity = lower slope, so bounds are inverted
            slope_bounds = (
                self.viscosity_to_slope(visc_upper) * self._slope_unit,
                self.viscosity_to_slope(visc_lower) * self._slope_unit,
            )
            slope_prior = uniform(slope_bounds[0].value, (slope_bounds[1] - slope_bounds[0]).value)
            priors = [D_prior, slope_prior]
        else:
            if len(priors) != 2:
                raise ValueError('Priors must be a list of length 2.')

        # Initialize base class with linear function
        super().__init__(
            data=diffusion,
            function=self._yeh_hummer_function,
            parameter_names=parameter_names,
            parameter_units=parameter_units,
            priors=priors,
            coordinate_name='box_length',
        )

    def _yeh_hummer_function(
        self,
        box_lengths: np.ndarray,
        D_0: float,
        slope: float,
    ) -> np.ndarray:
        """
        Yeh-Hummer function for finite-size correction fit (linear form).
        D_PBC = D_0 - slope / L

        :param box_lengths: Array of box lengths / Angstrom
        :param D_0: Infinite-system diffusion coefficient
        :param slope: i.e., (k_B * T * xi) / (6 * pi * eta)
        """
        return D_0 - slope / np.asarray(box_lengths)

    def _prepare_data_for_fit(self):
        """Prepare data in correct format for fitting."""
        # Convert box lengths to inverse values
        L_values = self.box_lengths.values
        inv_L = 1.0 / L_values

        # Get diffusion values and errors
        D_values = self.diffusion.values
        D_errors = np.sqrt(self.diffusion.variances)

        return inv_L, D_values, D_errors

    def _slope_to_viscosity(self, slope):
        """Convert slope to viscosity using Yeh-Hummer relation."""
        # slope = (k_B * T * xi) / (6 * pi * eta)
        # eta = (k_B * T * xi) / (6 * pi * slope)

        k_B_T = sc.to_unit(const.Boltzmann * self.temperature, 'J')

        # slope has units of [diffusion] * [length]
        slope_with_units = slope * self._slope_unit
        slope_SI = sc.to_unit(slope_with_units, 'm^3/s')

        eta = (k_B_T * self.xi_cubic) / (6 * np.pi * slope_SI)
        return sc.to_unit(eta, 'Pa*s')

    def viscosity_to_slope(self, eta):
        """Convert viscosity to slope for fitting."""
        slope = (const.Boltzmann * self.temperature * self.xi_cubic) / (6 * np.pi * eta)

        # Convert back to data units
        target_unit = self.diffusion.unit * self.box_lengths.unit
        return sc.to_unit(slope, target_unit).value

    def max_likelihood(self):
        """Find maximum likelihood parameters with better initial guess for YehHummer."""
        # Use linear fit for initial parameters
        inv_L, D_values, D_errors = self._prepare_data_for_fit()

        def linear_func(x, a, b):
            return a - b * x

        popt, _ = curve_fit(
            linear_func,
            inv_L,
            D_values,
            sigma=D_errors if np.any(D_errors > 0) else None,
            p0=[np.max(D_values), (D_values[0] - D_values[-1]) / (inv_L[0] - inv_L[-1])],
        )

        D_0_init = popt[0]
        slope_init = popt[1]

        # Use these as initial parameters for optimization
        x0 = [D_0_init, slope_init]

        result = minimize(self.nll, x0, method='L-BFGS-B')

        # Store results
        self.data_group['D_0'] = result.x[0] * self.parameter_units[0]
        self.data_group['slope'] = result.x[1] * self.parameter_units[1]

    def max_aposteriori(self):
        """Find maximum aposteriori parameters with better initial guess for YehHummer."""
        inv_L, D_values, D_errors = self._prepare_data_for_fit()
        A = np.column_stack((np.ones_like(inv_L), -inv_L))
        if np.any(D_errors > 0):
            A_w = A / D_errors[:, None]
            b_w = D_values / D_errors
        else:
            A_w = A
            b_w = D_values

        low, high = np.array([self._prior_support(p) for p in self.priors], dtype=float).T
        fit = lsq_linear(A_w, b_w, bounds=(low, high), method='bvls')
        popt = fit.unbounded_sol[0]
        x0 = fit.x.copy()

        out_of_prior = []
        for name, unit, prior, val, lo, hi in zip(
            self.parameter_names, self.parameter_units, self.priors, popt, low, high, strict=True
        ):
            if not np.isfinite(prior.logpdf(val)):
                out_of_prior.append(f"'{name}' = {val:g} {unit} (prior support: [{lo:g}, {hi:g}] {unit})")
        if out_of_prior:
            details = '; '.join(out_of_prior)
            warnings.warn(
                f'Unconstrained Yeh-Hummer fit lies outside the prior support for {details}. '
                'The MAP estimate and MCMC samples may be constrained by the prior boundary; '
                'check the priors and their units.',
                UserWarning,
                stacklevel=2,
            )

        # Ensure x0 has finite log_prior (handles float rounding at uniform edges and open boundaries)
        for i, (prior, lo, hi) in enumerate(zip(self.priors, low, high, strict=True)):
            if not np.isfinite(prior.logpdf(x0[i])):
                mid = float(prior.ppf(0.5))
                nudged = float(np.nextafter(x0[i], mid))
                if np.isfinite(prior.logpdf(nudged)):
                    x0[i] = nudged
                elif np.isfinite(lo) and x0[i] <= lo:
                    x0[i] = float(prior.ppf(0.01))
                elif np.isfinite(hi) and x0[i] >= hi:
                    x0[i] = float(prior.ppf(0.99))
                else:
                    x0[i] = mid

        # Optimize in rescaled coordinates so L-BFGS-B tolerances are scale-invariant for small D
        col_norms = np.linalg.norm(A_w, axis=0)
        scales = np.empty(len(self.priors), dtype=float)
        for i, prior in enumerate(self.priors):
            candidates = []
            if np.isfinite(col_norms[i]) and col_norms[i] > 0:
                candidates.append(1.0 / col_norms[i])
            width = float(prior.ppf(0.84) - prior.ppf(0.16))
            if np.isfinite(width) and width > 0:
                candidates.append(width)
            scales[i] = min(candidates) if candidates else (abs(x0[i]) or 1.0)

        opt_low = low.copy()
        opt_high = high.copy()
        for i, prior in enumerate(self.priors):
            mid = float(prior.ppf(0.5))
            if np.isfinite(opt_low[i]) and not np.isfinite(prior.logpdf(opt_low[i])):
                nudged = float(np.nextafter(opt_low[i], mid))
                if np.isfinite(prior.logpdf(nudged)):
                    opt_low[i] = nudged
            if np.isfinite(opt_high[i]) and not np.isfinite(prior.logpdf(opt_high[i])):
                nudged = float(np.nextafter(opt_high[i], mid))
                if np.isfinite(prior.logpdf(nudged)):
                    opt_high[i] = nudged

        scaled_bounds = [
            (
                (opt_low[i] - x0[i]) / scales[i] if np.isfinite(opt_low[i]) else None,
                (opt_high[i] - x0[i]) / scales[i] if np.isfinite(opt_high[i]) else None,
            )
            for i in range(len(self.priors))
        ]

        def scaled_nlp(z):
            return self.nlp(x0 + scales * z)

        f0 = scaled_nlp(np.zeros_like(x0))
        result = minimize(scaled_nlp, np.zeros_like(x0), method='L-BFGS-B', bounds=scaled_bounds)
        best_x = x0 + scales * result.x if (np.isfinite(result.fun) and result.fun <= f0) else x0
        for i, prior in enumerate(self.priors):
            if not np.isfinite(prior.logpdf(best_x[i])):
                mid = float(prior.ppf(0.5))
                nudged = float(np.nextafter(best_x[i], mid))
                if np.isfinite(prior.logpdf(nudged)):
                    best_x[i] = nudged

        self.data_group['D_0'] = best_x[0] * self.parameter_units[0]
        self.data_group['slope'] = best_x[1] * self.parameter_units[1]

    @property
    def D_infinite(self) -> sc.Variable | Samples:
        """Return infinite-system diffusion coefficient."""
        return self.data_group['D_0']

    @property
    def shear_viscosity(self) -> sc.Variable | Samples:
        """Return estimated shear viscosity (converted from slope samples)."""
        slope_data = self.data_group['slope']
        if isinstance(slope_data, Samples):
            # eta = (k_B * T * xi) / (6 * pi * slope)
            k_B_T = sc.to_unit(const.Boltzmann * self.temperature, 'J').value
            slope_to_SI = sc.to_unit(1.0 * self._slope_unit, 'm^3/s').value
            slopes_SI = slope_data.values * slope_to_SI
            viscosities = (k_B_T * self.xi_cubic) / (6 * np.pi * slopes_SI)
            return Samples(viscosities, unit=sc.Unit('Pa*s'))
        else:
            return self._slope_to_viscosity(slope_data.value)
