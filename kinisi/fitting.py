"""
Base classes for fitting analysis with MCMC sampling and Bayesian evidence estimation.
"""

# Copyright (c) kinisi developers.
# Distributed under the terms of the MIT License
# author: Andrew R. McCluskey (arm61), Fabian Zills (pythonfz)

from collections.abc import Callable

import numpy as np
import scipp as sc
from dynesty import NestedSampler
from emcee import EnsembleSampler
from scipy.linalg import pinvh
from scipy.optimize import minimize
from scipy.stats import uniform

from kinisi.samples import Samples


class FittingBase:
    """
    A base class for fitting analysis with MCMC sampling and Bayesian evidence estimation.

    This class provides common functionality for fitting models to data with uncertainties,
    including maximum likelihood estimation, MCMC sampling, and nested sampling for
    Bayesian evidence calculation.

    :param data: Data to fit (sc.DataArray with variances)
    :param function: A callable function that describes the relationship
    :param parameter_names: A tuple of parameter names for the function
    :param parameter_units: A tuple of sc.Unit objects corresponding to the parameter names
    :param priors: Prior probability distributions for the parameters of the function.
        Defaults to None, in which case a uniform distribution is defined with limits of
        +/- 50 percent of the max likelihood fit values.
    :param coordinate_name: Name of the coordinate to use as independent variable
    """

    def __init__(
        self,
        data,
        function: Callable,
        parameter_names: tuple[str, ...],
        parameter_units: tuple[sc.Unit, ...],
        priors: None | list = None,
        coordinate_name: str | None = None,
    ) -> 'FittingBase':
        self.data = data
        self.data_group = sc.DataGroup({'data': data})
        self.function = function
        self.priors = priors
        self.parameter_names = parameter_names
        self.parameter_units = parameter_units
        self.coordinate_name = coordinate_name

        if priors is not None:
            if len(priors) != len(self.parameter_names):
                raise ValueError(
                    f'Priors must be a list of length {len(self.parameter_names)}, got {len(priors)} instead.'
                )
            if not all(hasattr(p, 'logpdf') and hasattr(p, 'ppf') for p in priors):
                raise ValueError(
                    "Priors must provide 'logpdf' and 'ppf' methods (e.g., frozen scipy.stats distributions)."
                )

        if self.priors is None:
            # Perform initial fit
            self.max_likelihood()
        else:
            self.max_aposteriori()

        # Set default priors if not provided
        if self.priors is None:
            # sorted so that the bounds are in order when the best fit value is negative
            bounds = [
                sorted((self.data_group[p].value * 0.5, self.data_group[p].value * 1.5)) for p in self.parameter_names
            ]

            # Set up priors for nested sampling
            self.priors = [uniform(b[0], b[1] - b[0]) for b in bounds]

    def __repr__(self):
        """String representation."""
        return self.data_group.__repr__()

    def __str__(self):
        """String representation."""
        return self.data_group.__str__()

    def _repr_html_(self):
        """HTML representation."""
        return self.data_group._repr_html_()

    @property
    def logz(self) -> sc.Variable:
        """The log evidence of the model."""
        return self.data_group['logz']

    def get_independent_variable(self):
        """Get the independent variable values for fitting."""
        if self.coordinate_name:
            return self.data.coords[self.coordinate_name].values
        else:
            # Default to first coordinate
            coord_name = list(self.data.coords.keys())[0]
            return self.data.coords[coord_name].values

    def log_likelihood(self, parameters: tuple[float]) -> float:
        """
        Calculate the likelihood of the model given the data.

        :param parameters: The parameters of the model.
        :return: The likelihood of the model.
        """
        x_values = self.get_independent_variable()
        model = self.function(x_values, *parameters)

        covariance_matrix = np.diag(self.data.variances)
        y_values = self.data.values

        _, logdet = np.linalg.slogdet(covariance_matrix)
        logdet += np.log(2 * np.pi) * y_values.size
        inv = pinvh(covariance_matrix)

        diff = model - y_values
        logl = -0.5 * (logdet + np.matmul(diff.T, np.matmul(inv, diff)))

        return logl

    def nll(self, parameters: tuple[float]) -> float:
        """
        Calculate the negative log likelihood of the model given the data.

        :param parameters: The parameters of the model.
        :return: The negative log likelihood of the model.
        """
        return -self.log_likelihood(parameters)

    def log_prior(self, parameters: tuple[float]) -> float:
        """
        Calculate the log prior probability of the model parameters using a uniform prior.

        :param parameters: The parameters of the model.
        :return: The log prior probability of the model parameters.
        """
        return np.sum([self.priors[i].logpdf(parameters[i]) for i in range(len(parameters))])

    @staticmethod
    def _prior_support(prior) -> tuple[float, float]:
        """Return the ``(lower, upper)`` support of a prior distribution."""
        if hasattr(prior, 'support'):
            low, high = prior.support()
            return float(low), float(high)
        try:
            return float(prior.ppf(0.0)), float(prior.ppf(1.0))
        except Exception:
            return (-np.inf, np.inf)

    def log_posterior(self, parameters: tuple[float]) -> float:
        """
        Calculate the log posterior probability of the model parameters.

        :param parameters: The parameters of the model.
        :return: The log posterior probability of the model parameters.
        """
        lp = self.log_prior(parameters)
        if not np.isfinite(lp):
            return -np.inf
        return self.log_likelihood(parameters) + lp

    def nlp(self, parameters: tuple[float]) -> float:
        """
        Calculate the negative log posterior of the model given the data.

        :param parameters: The parameters of the model.
        :return: The negative log posterior of the model.
        """
        return -self.log_posterior(parameters)

    def prior_transform(self, parameters: tuple[float]) -> tuple[float]:
        """
        Transform the parameters from the prior space to the parameter space.

        :param parameters: The parameters of the model in prior space.
        :return: The parameters of the model in parameter space.
        """
        x = np.array(parameters)
        for i in range(len(x)):
            x[i] = self.priors[i].ppf(parameters[i])
        return x

    def max_likelihood(self) -> None:
        """Find the max likelihood fit parameters for the model."""
        if self.priors is not None:
            x0 = [p.mean() for p in self.priors]
        else:
            x0 = [1 for u in self.parameter_units]
        result = minimize(self.nll, x0).x
        for i, name in enumerate(self.parameter_names):
            self.data_group[name] = result[i] * self.parameter_units[i]

    def max_aposteriori(self) -> None:
        """Find the max aposteriori fit parameters for the model."""
        if self.priors is not None:
            x0 = [p.mean() for p in self.priors]
        else:
            x0 = [1 for u in self.parameter_units]
        result = minimize(self.nlp, x0).x
        for i, name in enumerate(self.parameter_names):
            self.data_group[name] = result[i] * self.parameter_units[i]

    def _validate_mcmc_start(self, values: np.ndarray) -> None:
        """Validate that the initial MCMC position has a finite log prior and log posterior."""
        out_of_prior = []
        for name, unit, prior, val in zip(self.parameter_names, self.parameter_units, self.priors, values, strict=True):
            if not np.isfinite(prior.logpdf(val)):
                low, high = self._prior_support(prior)
                out_of_prior.append(f"'{name}' = {val:g} {unit} (prior support: [{low:g}, {high:g}] {unit})")
        if out_of_prior:
            details = '; '.join(out_of_prior)
            raise ValueError(
                f'Initial MCMC starting position has a non-finite log prior for {details}. '
                'Adjust the priors or provide a valid x0 within the prior support.'
            )
        if not np.isfinite(self.log_posterior(values)):
            raise ValueError(
                'Initial MCMC starting position has a non-finite log posterior. '
                'Check the data, priors, or provide a valid x0.'
            )

    def _initialize_walkers(self, values: np.ndarray, n_walkers: int) -> np.ndarray:
        """Draw initial MCMC walker positions around ``values`` with finite log posterior."""
        ndim = len(self.parameter_names)
        scales = np.abs(values) * 1e-2
        for i, prior in enumerate(self.priors):
            low, high = self._prior_support(prior)
            has_finite_width = np.isfinite(low) and np.isfinite(high) and high > low
            if scales[i] == 0.0:
                if has_finite_width:
                    scales[i] = min(1e-2 * (high - low), 1e-2)
                elif hasattr(prior, 'std'):
                    std = float(prior.std())
                    scales[i] = 1e-2 * std if np.isfinite(std) and std > 0 else 1e-2
                else:
                    scales[i] = 1e-2
            elif has_finite_width:
                scales[i] = min(scales[i], 0.1 * (high - low))

        pos = values + scales * np.random.randn(n_walkers, ndim)
        max_retries = 200
        for i, prior in enumerate(self.priors):
            invalid = np.array([not np.isfinite(prior.logpdf(x)) for x in pos[:, i]])
            scale_i = scales[i]
            for attempt in range(max_retries):
                if not np.any(invalid):
                    break
                if attempt > 0 and attempt % 50 == 0:
                    scale_i *= 0.5
                n_bad = int(np.sum(invalid))
                pos[invalid, i] = values[i] + scale_i * np.random.randn(n_bad)
                invalid[invalid] = [not np.isfinite(prior.logpdf(x)) for x in pos[invalid, i]]
            if np.any(invalid):
                low, high = self._prior_support(prior)
                raise ValueError(
                    f'Could not initialize all MCMC walkers within prior support [{low:g}, {high:g}] '
                    f"{self.parameter_units[i]} for '{self.parameter_names[i]}'."
                )

        invalid_post = np.array([not np.isfinite(self.log_posterior(w)) for w in pos])
        retry_scales = scales.copy()
        for attempt in range(max_retries):
            if not np.any(invalid_post):
                break
            if attempt > 0 and attempt % 50 == 0:
                retry_scales *= 0.5
            n_bad = int(np.sum(invalid_post))
            pos[invalid_post] = values + retry_scales * np.random.randn(n_bad, ndim)
            invalid_post[invalid_post] = [not np.isfinite(self.log_posterior(w)) for w in pos[invalid_post]]

        if np.any(invalid_post):
            raise ValueError(
                'Could not initialize all MCMC walkers with a finite log posterior. '
                'Adjust the priors or provide a valid x0.'
            )
        return pos

    def mcmc(
        self,
        x0: tuple[sc.Variable] | None = None,
        n_samples: int = 1000,
        n_walkers: int = 32,
        n_burn: int = 500,
        n_thin: int = 10,
        progress: bool = True,
    ) -> None:
        """
        Perform MCMC sampling of the model parameters.

        :param x0: Initial starting position for MCMC sampling. Optional, defaults to max likelihood/aposteriori or mean of samples.
        :param n_samples: Number of samples to generate. Optional, defaults to 1000.
        :param n_walkers: Number of MCMC walkers. Optional, defaults to 32.
        :param n_burn: Number of burn-in samples. Optional, defaults to 500.
        :param n_thin: Thinning factor. Optional, defaults to 10.
        :param progress: Whether to show the progress bar. Optional, defaults to True.
        """
        if x0 is not None:
            if len(x0) != len(self.parameter_names):
                raise ValueError('x0 must contain one initial value per parameter')
            for i, x in enumerate(x0):
                if self.data_group[self.parameter_names[i]].unit != x.unit:
                    raise TypeError('x0 inputs must have the same units as parameters')
            values = np.array([x.value for x in x0], dtype=float)
        elif isinstance(self.data_group[self.parameter_names[0]], Samples):
            values = np.array([sc.mean(self.data_group[p]).value for p in self.parameter_names], dtype=float)
        else:
            values = np.array([self.data_group[p].value for p in self.parameter_names], dtype=float)

        self._validate_mcmc_start(values)
        pos = self._initialize_walkers(values, n_walkers)
        nwalkers, ndim = pos.shape

        sampler = EnsembleSampler(nwalkers, ndim, self.log_posterior)
        sampler.run_mcmc(pos, n_samples + n_burn, progress=progress, progress_kwargs={'desc': 'MCMC Sampling'})
        flatchain = sampler.get_chain(discard=n_burn, thin=n_thin, flat=True)
        for i, name in enumerate(self.parameter_names):
            self.data_group[name] = Samples(flatchain[:, i], unit=self.parameter_units[i])

    def nested_sampling(self) -> None:
        """Perform nested sampling to estimate the Bayesian evidence of the model."""
        sampler = NestedSampler(self.log_likelihood, self.prior_transform, ndim=len(self.parameter_names))
        sampler.run_nested()
        self.data_group['logz'] = sc.scalar(
            value=sampler.results.logz[-1], variance=sampler.results.logzerr[-1], unit=sc.units.dimensionless
        )
        equal_weighted_samples = sampler.results.samples_equal()
        for i, name in enumerate(self.parameter_names):
            self.data_group[name] = Samples(equal_weighted_samples[:, i], unit=self.parameter_units[i])

    @property
    def flatchain(self) -> sc.DataGroup:
        """The flatchain of the MCMC samples."""
        flatchain = {name: self.data_group[name] for name in self.parameter_names}
        return sc.DataGroup(**flatchain)

    @property
    def distribution(self) -> np.ndarray:
        """
        A distribution of samples for the relationship that can be used for easy
        plotting of credible intervals.
        """
        if isinstance(self.data_group[self.parameter_names[0]], Samples):
            parameters = np.array([self.data_group[name].values for name in self.parameter_names])
            x_values = self.get_independent_variable()
            return self.function(x_values[:, np.newaxis], *parameters)
        else:
            raise ValueError(
                'Distribution can only be calculated for Samples objects. Please run mcmc() first to obtain Samples.'
            )
