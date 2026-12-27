"""
Tests for the YehHummer finite-size correction module.
"""

import numpy as np
import pytest
import scipp as sc
from scipy.stats import uniform

from kinisi.yeh_hummer import YehHummer


class TestYehHummer:
    """Tests for the YehHummer class."""

    def test_yeh_hummer_function(self):
        """Test the Yeh-Hummer fitting function."""
        box_lengths = np.array([20.0, 30.0, 40.0])
        D_values = np.array([5.0e-5, 5.2e-5, 5.4e-5])
        D_errors = np.array([0.1e-5, 0.1e-5, 0.1e-5])

        td = sc.DataArray(
            data=sc.array(dims=['system'], values=D_values, variances=D_errors**2, unit='cm^2/s'),
            coords={'box_length': sc.Variable(dims=['system'], values=box_lengths, unit='angstrom')},
        )

        yh = YehHummer(td, temperature=sc.scalar(298, unit='K'))

        # Test the internal function: D_PBC = D_0 - slope / L
        D_0 = 6.0e-5
        slope = 1.0e-6
        result = yh._yeh_hummer_function(box_lengths, D_0, slope)
        expected = D_0 - slope / box_lengths

        np.testing.assert_array_almost_equal(result, expected)

    def test_yeh_hummer_tip3p_data(self):
        """Test YehHummer with TIP3P water data from the example."""
        # TIP3P water data from Yeh & Hummer paper (corrected values)
        box_lengths = np.array([18.58, 23.42, 29.51, 37.19, 46.86])  # Angstroms
        D_values = np.array([4.884e-5, 5.123e-5, 5.315e-5, 5.466e-5, 5.590e-5])  # cm^2/s
        D_errors = np.array([0.032e-5, 0.027e-5, 0.014e-5, 0.011e-5, 0.013e-5])  # cm^2/s

        # Create DataArray
        td = sc.DataArray(
            data=sc.array(dims=['system'], values=D_values, variances=D_errors**2, unit='cm^2/s'),
            coords={'box_length': sc.Variable(dims=['system'], values=box_lengths, unit='angstrom')},
        )

        # Create YehHummer object
        yh = YehHummer(td, temperature=sc.scalar(298, unit='K'))

        # Check that parameters are reasonable
        assert yh.D_infinite.value > 0
        assert yh.shear_viscosity.value > 0

        # Check units
        assert yh.D_infinite.unit == sc.Unit('cm^2/s')
        assert yh.shear_viscosity.unit == sc.Unit('Pa*s')

        # Check that D_infinite is larger than any measured value (should be extrapolated to infinite size)
        assert yh.D_infinite.value > np.max(D_values)

        # Check that viscosity is in reasonable range for water at 298K (should be around 1e-3 Pa*s)
        assert 1e-4 < yh.shear_viscosity.value < 1e-2

    def test_yeh_hummer_mcmc(self):
        """Test MCMC functionality with reduced sample size."""
        # Use smaller dataset for faster testing
        box_lengths = np.array([20.0, 30.0, 40.0])  # Angstroms
        D_values = np.array([5.0e-5, 5.2e-5, 5.4e-5])  # cm^2/s
        D_errors = np.array([0.1e-5, 0.1e-5, 0.1e-5])  # cm^2/s

        td = sc.DataArray(
            data=sc.array(dims=['system'], values=D_values, variances=D_errors**2, unit='cm^2/s'),
            coords={'box_length': sc.Variable(dims=['system'], values=box_lengths, unit='angstrom')},
        )

        yh = YehHummer(td, temperature=sc.scalar(298, unit='K'))

        # Run MCMC with small sample size for testing
        yh.mcmc(n_samples=50, n_walkers=8, n_burn=20, n_thin=2)

        # Check that we get Samples objects
        from kinisi.samples import Samples

        assert isinstance(yh.D_infinite, Samples)
        assert isinstance(yh.shear_viscosity, Samples)

        # Check that distribution property works
        dist = yh.distribution
        assert dist.shape[0] == len(box_lengths)  # Number of data points
        assert dist.shape[1] > 0  # Number of samples

    def test_yeh_hummer_priors(self):
        """Test YehHummer with custom priors."""
        box_lengths = np.array([20.0, 30.0, 40.0])
        D_values = np.array([5.0e-5, 5.2e-5, 5.4e-5])
        D_errors = np.array([0.1e-5, 0.1e-5, 0.1e-5])

        td = sc.DataArray(
            data=sc.array(dims=['system'], values=D_values, variances=D_errors**2, unit='cm^2/s'),
            coords={'box_length': sc.Variable(dims=['system'], values=box_lengths, unit='angstrom')},
        )

        # Custom priors
        priors = (
            uniform(4e-5, 7e-5),  # D_0 prior
            uniform(1e-4, 1e-2),  # slope prior
        )

        yh = YehHummer(td, temperature=sc.scalar(298, unit='K'), priors=priors)

        # Check that fitted values are within priors
        D_low, D_high = priors[0].support()
        slope_low, slope_high = priors[1].support()
        assert D_low <= yh.D_infinite.value <= D_high
        assert slope_low <= yh.data_group['slope'].value <= slope_high

    def test_yeh_hummer_properties(self):
        """Test YehHummer property accessors."""
        box_lengths = np.array([20.0, 30.0, 40.0])
        D_values = np.array([5.0e-5, 5.2e-5, 5.4e-5])
        D_errors = np.array([0.1e-5, 0.1e-5, 0.1e-5])

        td = sc.DataArray(
            data=sc.array(dims=['system'], values=D_values, variances=D_errors**2, unit='cm^2/s'),
            coords={'box_length': sc.Variable(dims=['system'], values=box_lengths, unit='angstrom')},
        )

        yh = YehHummer(td, temperature=sc.scalar(298, unit='K'))

        # Test property accessors
        assert yh.D_infinite == yh.data_group['D_0']
        # slope is stored in data_group, viscosity is computed from slope
        assert 'slope' in yh.data_group.keys()
        assert yh.shear_viscosity.unit == sc.Unit('Pa*s')

        # Test that the object has string representations
        assert len(str(yh)) > 0
        assert len(repr(yh)) > 0

    def test_yeh_hummer_invalid_priors(self):
        """Test YehHummer with invalid priors."""
        box_lengths = np.array([20.0, 30.0, 40.0])
        D_values = np.array([5.0e-5, 5.2e-5, 5.4e-5])
        D_errors = np.array([0.1e-5, 0.1e-5, 0.1e-5])

        td = sc.DataArray(
            data=sc.array(dims=['system'], values=D_values, variances=D_errors**2, unit='cm^2/s'),
            coords={'box_length': sc.Variable(dims=['system'], values=box_lengths, unit='angstrom')},
        )

        # Wrong number of bounds
        priors = [uniform(4e-5, 7e-5)]  # Only one bound

        with pytest.raises(ValueError, match='Priors must be a list of length 2.'):
            YehHummer(td, temperature=sc.scalar(298, unit='K'), priors=priors)

    @pytest.mark.parametrize(
        ('viscosity', 'ratio', 'noise'),
        [
            (0.050, 1.35, 0.02),
            (0.200, 1.10, 0.005),
            (0.200, 1.10, 0.05),
        ],
    )
    def test_yeh_hummer_default_priors_cover_small_box_and_viscous_liquids(self, viscosity, ratio, noise):
        """Test that default priors accommodate small boxes (D_inf > 1.2 * D_max) and viscous liquids (> 0.1 Pa*s)."""
        from scipp.constants import Boltzmann

        T = sc.scalar(298.0, unit='K')
        L = np.array([25.0, 32.0, 40.0, 50.0])
        k = Boltzmann * T * 2.837297 / (6 * np.pi * sc.scalar(viscosity, unit='Pa*s'))
        slope = sc.to_unit(k, 'cm^2/s*angstrom').value
        D_inf = slope / L[-1] * ratio / (ratio - 1)
        D = D_inf - slope / L
        err = np.full(4, noise * D_inf)
        td = sc.DataArray(
            sc.array(dims=['system'], values=D, variances=err**2, unit='cm^2/s'),
            coords={'box_length': sc.array(dims=['system'], values=L, unit='angstrom')},
        )
        A = np.c_[np.ones(4), -1 / L] / err[:, None]
        exact_rel_err = np.sqrt(np.linalg.inv(A.T @ A)[0, 0]) / D_inf

        np.random.seed(1)
        yh = YehHummer(td, temperature=T)
        yh.max_likelihood()
        start = [yh.data_group[n].value for n in ('D_0', 'slope')]
        assert np.isfinite(yh.log_prior(start))

        yh.mcmc(n_samples=600, n_walkers=32, n_burn=300, n_thin=10, progress=False)
        d0_samples = yh.D_infinite.values
        assert len(np.unique(d0_samples)) > 32
        np.testing.assert_allclose(d0_samples.mean(), D_inf, rtol=0.15)
        rel_err = d0_samples.std() / D_inf
        assert 0.5 * exact_rel_err < rel_err < 1.5 * exact_rel_err

    def test_yeh_hummer_mle_outside_custom_prior_raises(self):
        """Test that mcmc raises ValueError if max_likelihood() lies outside custom priors."""
        box_lengths = np.array([20.0, 30.0, 40.0])
        D_values = np.array([5.0e-5, 5.2e-5, 5.4e-5])
        D_errors = np.array([0.1e-5, 0.1e-5, 0.1e-5])
        td = sc.DataArray(
            data=sc.array(dims=['system'], values=D_values, variances=D_errors**2, unit='cm^2/s'),
            coords={'box_length': sc.Variable(dims=['system'], values=box_lengths, unit='angstrom')},
        )
        # Tight D_0 prior that excludes the MLE (~5.76e-5)
        priors = [uniform(4.0e-5, 1.0e-5), uniform(1e-6, 1e-2)]
        yh = YehHummer(td, temperature=sc.scalar(298, unit='K'), priors=priors)
        # MAP should stay inside prior support
        assert 4.0e-5 <= yh.D_infinite.value <= 5.0e-5
        # MLE ignores priors and lands outside; mcmc must then raise ValueError naming 'D_0'
        yh.max_likelihood()
        assert yh.D_infinite.value > 5.0e-5
        orig_d0 = yh.D_infinite
        with pytest.raises(ValueError, match=r"'D_0'.*prior support"):
            yh.mcmc(n_samples=20, n_walkers=8, n_burn=10, progress=False)
        assert yh.D_infinite == orig_d0

    def test_yeh_hummer_map_respects_custom_prior_and_mcmc_moves(self):
        """Test that YehHummer MAP respects constraining priors and subsequent mcmc moves."""
        box_lengths = np.array([20.0, 30.0, 40.0])
        D_values = np.array([5.0e-5, 5.2e-5, 5.4e-5])
        D_errors = np.array([0.1e-5, 0.1e-5, 0.1e-5])
        td = sc.DataArray(
            data=sc.array(dims=['system'], values=D_values, variances=D_errors**2, unit='cm^2/s'),
            coords={'box_length': sc.Variable(dims=['system'], values=box_lengths, unit='angstrom')},
        )
        priors = [uniform(4.0e-5, 1.5e-5), uniform(1e-6, 1e-2)]
        yh = YehHummer(td, temperature=sc.scalar(298, unit='K'), priors=priors)
        assert 4.0e-5 <= yh.D_infinite.value <= 5.5e-5
        np.random.seed(7)
        yh.mcmc(n_samples=60, n_walkers=16, n_burn=20, n_thin=2, progress=False)
        d0_vals = yh.D_infinite.values
        assert np.all((d0_vals >= 4.0e-5) & (d0_vals <= 5.5e-5))
        assert len(np.unique(d0_vals)) > 16
