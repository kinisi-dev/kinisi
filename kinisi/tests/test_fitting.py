"""
Tests for fitting module
"""

# Copyright (c) kinisi developers.
# Distributed under the terms of the MIT License.
# author: Andrew R. McCluskey (arm61)

# pylint: disable=R0201

import unittest
from unittest import mock

import numpy as np
import pytest
import scipp as sc
from numpy.testing import assert_almost_equal, assert_equal
from scipy.stats import norm, uniform
from scipy.stats._distn_infrastructure import rv_frozen

from kinisi import fitting
from kinisi.samples import Samples

temp = sc.linspace(start=5, stop=50, num=10, dim='temperature', unit=sc.units.K)
D = sc.linspace(start=5, stop=50, num=10, unit='cm^2 / s', dim='temperature')
D.variances = D.values * 0.1  # 10% uncertainty
data = sc.DataArray(data=D, coords={'temperature': temp})


def straight_line(x, m, c):
    """
    A simple linear function for testing purposes.

    :param x: The independent variable.
    :param m: The slope of the line.
    :param c: The y-intercept of the line.
    :return: The value of the linear function at x.
    """
    return m * x + c


class TestFittingBase(unittest.TestCase):
    """
    Unit tests for FittingBase class
    """

    def test_init(self):
        """
        Test the initialisation of FittingBase class
        """
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')))
        assert_equal(td.function, straight_line)
        assert td.parameter_names == ('m', 'c')
        assert td.parameter_units == (sc.Unit('m/s'), sc.Unit('m'))
        assert isinstance(td.data_group['m'], sc.Variable)
        assert isinstance(td.data_group['c'], sc.Variable)
        assert isinstance(td.priors[0], rv_frozen)
        assert isinstance(td.priors[1], rv_frozen)

    def test_init_default_priors_negative_value(self):
        """
        Test that the default priors are valid when a best fit value is negative
        """
        negative = sc.DataArray(data=-D, coords={'temperature': temp})
        td = fitting.FittingBase(negative, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')))
        m = td.data_group['m'].value
        assert m < 0
        assert_almost_equal(td.priors[0].support(), (1.5 * m, 0.5 * m))
        assert np.isfinite(td.log_prior((m, td.data_group['c'].value)))

    def test_init_priors(self):
        """
        Test the initialisation of FittingBase class with priors
        """
        priors = [uniform(0, 1), uniform(0, 1e20)]
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')), priors=priors)
        assert_equal(td.function, straight_line)
        assert td.parameter_names == ('m', 'c')
        assert td.parameter_units == (sc.Unit('m/s'), sc.Unit('m'))
        assert td.priors[0] == priors[0]
        assert td.priors[1] == priors[1]

    def test_init_norm_priors(self):
        """
        Test the initialisation of the FittingBase Class
        """
        priors = [norm(10, 1), norm(0, 1)]
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')), priors=priors)
        assert_equal(td.function, straight_line)
        assert td.parameter_names == ('m', 'c')
        assert td.parameter_units == (sc.Unit('m/s'), sc.Unit('m'))
        assert td.priors[0] == priors[0]
        assert td.priors[1] == priors[1]

    def test_init_wrong_priors(self):
        """
        Test the initialisation of FittingBase class with wrong number of priors
        """
        with self.assertRaises(ValueError):
            priors = [uniform(0, 1), uniform(0, 1e20), uniform(0, 1)]
            fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')), priors=priors)

    def test_repr(self):
        """
        Test the string representation of FittingBase class
        """
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')))
        assert str(td.__repr__()) == str(td.data_group.__repr__())

    def test_str(self):
        """
        Test the string representation of FittingBase class
        """
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')))
        assert str(td) == str(td.data_group)

    def test_repr_html(self):
        """
        Test the HTML representation of FittingBase class
        """
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')))
        assert isinstance(td._repr_html_(), str)

    def test_log_likelihood(self):
        """
        Test the log-likelihood function of FittingBase class
        """
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')))
        assert isinstance(td.log_likelihood([1, 0]), float)
        assert_almost_equal(td.log_likelihood([1, 0]), -13.275855715784758)

    def test_nll(self):
        """
        Test the negative log-likelihood function of FittingBase class
        """
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')))
        assert isinstance(td.nll([1, 0]), float)
        assert_almost_equal(td.nll([1, 0]), 13.275855715784758)

    def test_log_prior(self):
        """
        Test the log-prior function of FittingBase class
        """
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')))
        assert isinstance(td.log_prior([1, 0]), float)
        assert_almost_equal(td.log_prior([1, 0]), -np.inf)

    def test_mcmc(self):
        """
        Test the MCMC sampling function of FittingBase class
        """
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')))
        td.mcmc(n_samples=10, n_burn=5, n_walkers=32)
        assert isinstance(td.data_group['m'], Samples)
        assert isinstance(td.data_group['c'], Samples)
        assert td.data_group['m'].shape == (32,)
        assert td.data_group['c'].shape == (32,)

    def test_mcmc_no_progress(self):
        """
        Test that the MCMC progress bar can be turned off
        """
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')))
        with mock.patch('kinisi.fitting.EnsembleSampler') as sampler:
            sampler.return_value.get_chain.return_value = np.zeros((10, 2))
            td.mcmc(n_samples=10, n_burn=5, n_walkers=32, progress=False)
        assert sampler.return_value.run_mcmc.call_args.kwargs['progress'] is False

    def test_mcmc_x0(self):
        """
        Test the MCMC sampling function with a valid x0 value inside the prior.
        """
        priors = [uniform(0, 2), uniform(-1, 2)]
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')), priors=priors)
        td.mcmc(x0=(1 * sc.Unit('m/s'), 0.5 * sc.Unit('m')), n_samples=10, n_burn=5, n_walkers=32, progress=False)
        assert isinstance(td.data_group['m'], Samples)
        assert isinstance(td.data_group['c'], Samples)
        assert td.data_group['m'].shape == (32,)
        assert td.data_group['c'].shape == (32,)

    def test_mcmc_x0_outside_prior(self):
        """
        Test that mcmc raises ValueError naming the offending parameter when x0 is outside the prior.
        """
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')))
        orig_m = td.data_group['m']
        orig_c = td.data_group['c']
        with pytest.raises(ValueError, match=r"'c'.*prior support"):
            td.mcmc(x0=(1 * sc.Unit('m/s'), 0.5 * sc.Unit('m')), n_samples=10, n_burn=5, n_walkers=32, progress=False)
        # Ensure data_group was not mutated on failure
        assert td.data_group['m'] == orig_m
        assert td.data_group['c'] == orig_c

    def test_mcmc_mle_outside_prior_raises(self):
        """
        Test that mcmc raises ValueError when max_likelihood() lands outside the priors.
        """
        priors = [uniform(5, 5), uniform(-1, 2)]  # m MLE is ~1.0, outside [5, 10]
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')), priors=priors)
        td.max_likelihood()
        orig_m = td.data_group['m']
        with pytest.raises(ValueError, match=r"'m'.*\[5, 10\]"):
            td.mcmc(n_samples=10, n_burn=5, n_walkers=16, progress=False)
        assert td.data_group['m'] == orig_m

    def test_mcmc_boundary_hugging_and_zero_start(self):
        """
        Test that walkers starting on/near a prior edge or at 0.0 remain valid and move.
        """
        priors = [uniform(0.5, 0.5), uniform(-1.0, 2.0)]  # m in [0.5, 1.0], c in [-1.0, 1.0]
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')), priors=priors)
        np.random.seed(42)
        td.mcmc(
            x0=(1.0 * sc.Unit('m/s'), 0.0 * sc.Unit('m')),
            n_samples=50,
            n_burn=20,
            n_walkers=16,
            n_thin=2,
            progress=False,
        )
        m_vals = td.data_group['m'].values
        c_vals = td.data_group['c'].values
        assert np.all((m_vals >= 0.5) & (m_vals <= 1.0))
        assert np.all((c_vals >= -1.0) & (c_vals <= 1.0))
        assert len(np.unique(m_vals)) > 16
        assert len(np.unique(c_vals)) > 16

    def test_mcmc_duck_typed_prior(self):
        """
        Test that custom priors implementing only logpdf and ppf work in mcmc and validation.
        """

        class DuckUniform:
            def __init__(self, low, high):
                self._low = low
                self._high = high

            def logpdf(self, x):
                return -np.log(self._high - self._low) if self._low <= x <= self._high else -np.inf

            def ppf(self, q):
                return self._low + q * (self._high - self._low)

            def mean(self):
                return 0.5 * (self._low + self._high)

        priors = [DuckUniform(0.5, 1.5), DuckUniform(-1.0, 1.0)]
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')), priors=priors)
        with pytest.raises(ValueError, match=r"'m'.*\[0\.5, 1\.5\]"):
            td.mcmc(x0=(2.0 * sc.Unit('m/s'), 0.0 * sc.Unit('m')), n_samples=10, n_burn=5, n_walkers=8, progress=False)
        td.mcmc(
            x0=(1.0 * sc.Unit('m/s'), 0.0 * sc.Unit('m')),
            n_samples=20,
            n_burn=10,
            n_walkers=8,
            n_thin=2,
            progress=False,
        )
        assert len(np.unique(td.data_group['m'].values)) > 8

    def test_log_posterior_short_circuits_outside_prior(self):
        """
        Test that log_posterior returns -inf without calling log_likelihood when log_prior is -inf.
        """

        def exploding_model(x, m, c):
            return np.full_like(x, np.nan)

        priors = [uniform(0, 1), uniform(0, 1)]
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')), priors=priors)
        td.function = exploding_model
        assert td.log_posterior((5.0, 0.5)) == -np.inf

    def test_mcmc_likelihood_domain_boundary_recovers_walkers(self):
        """
        Test that _initialize_walkers recovers finite-posterior walkers when likelihood is invalid on part of prior.
        """

        def positive_c_model(x, m, c):
            if c < 0:
                return np.full_like(x, np.nan)
            return m * x + c

        priors = [uniform(0.5, 1.0), uniform(-1.0, 2.0)]
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')), priors=priors)
        td.function = positive_c_model
        np.random.seed(0)
        pos = td._initialize_walkers(np.array([1.0, 1e-4]), n_walkers=16)
        assert np.all(pos[:, 1] >= 0)
        assert np.all(np.isfinite([td.log_posterior(w) for w in pos]))

    def test_mcmc_x0_wrong_unit(self):
        """
        Test the MCMC sampling function with an x0 value.
        """
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')))
        with pytest.raises(TypeError):
            td.mcmc(x0=(1 * sc.Unit('m'), 0.5 * sc.Unit('m')), n_samples=10, n_burn=5, n_walkers=32)

    def test_nested_sampling(self):
        """
        Test the nested sampling function of FittingBase class
        """
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')))
        td.nested_sampling()
        assert isinstance(td.data_group['m'], Samples)
        assert isinstance(td.data_group['c'], Samples)
        assert isinstance(td.logz, sc.Variable)

    def test_nested_sampling_norm_priors(self):
        """
        Test the nested sampling function of FittingBase class where priors are norm
        """
        td = fitting.FittingBase(
            data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')), priors=[norm(1, 1), norm(0, 1)]
        )
        td.nested_sampling()
        assert isinstance(td.data_group['m'], Samples)
        assert isinstance(td.data_group['c'], Samples)
        assert isinstance(td.logz, sc.Variable)

    def test_flatchain(self):
        """
        Test the flatchain property of FittingBase class
        """
        td = fitting.FittingBase(data, straight_line, ('m', 'c'), (sc.Unit('m/s'), sc.Unit('m')))
        td.mcmc(n_samples=10, n_burn=5, n_walkers=32)
        td.mcmc(n_samples=10, n_burn=5, n_walkers=32)
        assert isinstance(td.flatchain, sc.DataGroup)
        assert len(td.flatchain) == 2
        assert td.flatchain.shape == (32,)
