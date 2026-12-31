"""
Tests for the jump_diffusion_analyzer module
"""

# Copyright (c) kinisi developers.
# Distributed under the terms of the MIT License.
# author: Oskar G. Soulas (osoulas)

import os
import unittest
import warnings

import MDAnalysis as mda
import scipp as sc
from numpy.testing import assert_almost_equal
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp import Xdatcar
from scipp.testing import assert_allclose

from kinisi.analyze import JumpDiffusionAnalyzer
from kinisi.analyzer import Analyzer
from kinisi.samples import Samples
from kinisi.tests import TEST_FILE_PATH

file_path = TEST_FILE_PATH / 'example_XDATCAR.gz'
xd = Xdatcar(file_path)
ase_traj = [AseAtomsAdaptor.get_atoms(struct) for struct in xd.structures]
da_params = {'specie': 'Li', 'time_step': 2.0 * sc.Unit('ps'), 'step_skip': 50 * sc.Unit('dimensionless')}

mda_universe = mda.Universe(
    TEST_FILE_PATH / 'example_LAMMPS.data',
    TEST_FILE_PATH / 'example_LAMMPS.dcd',
    format='LAMMPS',
)
mda_params = {'specie': '1', 'time_step': 0.005 * sc.Unit('fs'), 'step_skip': 250 * sc.Unit('dimensionless')}


class TestJumpDiffusionAnalyzer(unittest.TestCase):
    """
    Tests for the JumpDiffusionAnalyzer class.
    """

    def test_to_hdf5(cls):
        analyzer = JumpDiffusionAnalyzer._from_xdatcar(xd, **da_params)
        test_file = 'test_save.h5'
        analyzer.to_hdf5(test_file)
        file_exists = os.path.exists(test_file)
        os.remove(test_file)
        assert file_exists

    def test_load_hdf(cls):
        test_file = TEST_FILE_PATH / 'example_DiffusionAnalyzer.h5'
        analyzer = JumpDiffusionAnalyzer.from_hdf5(test_file)
        analyzer_2 = Analyzer.from_hdf5(test_file)
        assert analyzer.trajectory._to_datagroup() == analyzer_2.trajectory._to_datagroup()
        assert type(analyzer) is type(analyzer_2)

    def test_round_trip_hdf5(self):
        xd = Xdatcar(TEST_FILE_PATH / 'example_XDATCAR.gz')
        da_params = {'specie': 'Li', 'time_step': 2.0 * sc.Unit('fs'), 'step_skip': 50 * sc.Unit('dimensionless')}
        analyzer = JumpDiffusionAnalyzer._from_xdatcar(xd, **da_params)
        test_file = 'test_save.h5'
        analyzer.to_hdf5(test_file)
        analyzer_2 = JumpDiffusionAnalyzer.from_hdf5(test_file)
        analyzer_3 = Analyzer.from_hdf5(test_file)
        if os.path.exists(test_file):
            os.remove(test_file)
        assert analyzer.trajectory._to_datagroup() == analyzer_2.trajectory._to_datagroup()
        assert type(analyzer) is type(analyzer_2)
        assert analyzer.trajectory._to_datagroup() == analyzer_3.trajectory._to_datagroup()
        assert type(analyzer) is type(analyzer_3)

    def test_properties(self):
        with warnings.catch_warnings(record=True) as _:
            a = JumpDiffusionAnalyzer.from_xdatcar(xd, **da_params)
            assert_allclose(a.dt, a.da.coords['time interval'])
            assert_almost_equal(a.mstd.values, a.da.values)
            assert_almost_equal(a.mstd.variances, a.da.variances)
            a_ase = JumpDiffusionAnalyzer.from_ase(ase_traj, **da_params)
            assert_allclose(a_ase.dt, a_ase.da.coords['time interval'])
            assert_almost_equal(a_ase.mstd.values, a_ase.da.values)
            assert_almost_equal(a_ase.mstd.variances, a_ase.da.variances)

    def test_diffusion(self):
        with warnings.catch_warnings(record=True) as _:
            a = JumpDiffusionAnalyzer.from_xdatcar(xd, **da_params)
            assert_allclose(a.dt, a.da.coords['time interval'])
            assert_almost_equal(a.mstd.values, a.da.values)
            assert_almost_equal(a.mstd.variances, a.da.variances)
            a.jump_diffusion(0 * sc.Unit('ps'))
            assert isinstance(a.D_J, Samples)
            assert a.D_J.unit == sc.Unit('cm^2/s')
            assert a.flatchain['D_J'].shape == (3200,)
            assert a.flatchain['intercept'].shape == (3200,)

    def test_from_universe(self):
        """Test creating JumpDiffusionAnalyzer from MDAnalysis Universe."""
        with warnings.catch_warnings(record=True) as _:
            a = JumpDiffusionAnalyzer.from_universe(trajectory=mda_universe, **mda_params)
            assert_allclose(a.dt, a.da.coords['time interval'])
            assert_almost_equal(a.mstd.values, a.da.values)
            assert_almost_equal(a.mstd.variances, a.da.variances)

    def test_distributions_no_intercept(self):
        """Test distributions property when intercept is None (fit_intercept=False)."""
        with warnings.catch_warnings(record=True) as _:
            a = JumpDiffusionAnalyzer.from_xdatcar(xd, **da_params)
            a.jump_diffusion(0 * sc.Unit('ps'), fit_intercept=False, n_samples=100, n_burn=50, progress=False)
            assert a.diff.intercept is None
            dist = a.distributions
            assert dist.shape[0] == a.dt.size
            assert dist.shape[1] > 0
