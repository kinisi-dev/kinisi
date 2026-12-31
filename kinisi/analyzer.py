"""
The Analyzer class is the main API interface for users to :py:mod:`kinisi`.
Typically, it is expected that the user would access a specific :py:class:`Analyzer`,
such as the :py:class:`DiffusionAnalyzer`, which sub-class this class.

Note, that all of the :py:attr:`classmethod` functions for the :py:class:`Analyzer`
are intended for internal use.
"""

# Copyright (c) kinisi developers.
# Distributed under the terms of the MIT License.
# author: Andrew R. McCluskey (arm61), Harry Richardson (Harry-Rich) and Oskar G. Soulas (osoulas).

import importlib
from typing import TYPE_CHECKING, Union

import numpy as np
import scipp as sc
from scipp.typing import VariableLikeType

from kinisi.ase import ASEParser
from kinisi.diffusion import Diffusion
from kinisi.mdanalysis import MDAnalysisParser
from kinisi.parser import Parser
from kinisi.pymatgen import PymatgenParser

if TYPE_CHECKING:
    import ase
    import ase.io.trajectory
    import MDAnalysis.core.universe
    import pymatgen.core.periodic_table
    import pymatgen.io.vasp.outputs


class Analyzer:
    """
    This class is the superclass for the :py:class:`kinisi.analyze.DiffusionAnalyzer`,
    :py:class:`kinisi.analyze.JumpDiffusionAnalyzer` and :py:class:`kinisi.analyze.ConductivityAnalyzer` classes.

    :param trajectory: The parsed trajectory from some input file. This will be of type :py:class:`Parser`, but
        the specifics depend on the parser that is used.
    """

    def __init__(self, trajectory: Parser) -> None:
        self.trajectory = trajectory

    def to_hdf5(self, filename: str) -> None:
        """
        Save the :py:class:`Analyzer` object to an HDF5 file.

        :param filename: The name of the file to save the object to.
        """
        group = self.__dict__.copy()

        for key, value in group.items():
            if key == 'trajectory':
                group[key] = self.trajectory._to_datagroup(hdf5=True)
            elif key == 'diff':
                group[key] = self.diff._to_datagroup()
            elif value is None:
                group[key] = sc.scalar(value=np.nan, dtype='float64')
        group['__class__'] = f'{self.__class__.__module__}.{self.__class__.__name__}'
        sc.DataGroup(group).save_hdf5(filename)

    @classmethod
    def from_hdf5(cls, filename: str) -> 'Analyzer':
        """
        Load the :py:class:`Analyzer` object from an HDF5 file.

        :param filename: The name of the file to load the object from.
        """
        datagroup = sc.io.load_hdf5(filename)

        class_path = str(datagroup['__class__'])
        module_name, class_name = class_path.rsplit('.', 1)
        module = importlib.import_module(module_name)
        klass = getattr(module, class_name)

        obj = klass.__new__(klass)

        for key, value in datagroup.items():
            if key == 'trajectory':
                setattr(obj, key, Parser._from_datagroup(value))
            elif key == 'diff':
                setattr(obj, key, Diffusion._from_datagroup(value))
            elif key != '__class__':
                if type(value) is sc.Variable and value.ndim == 0 and np.isnan(value.value):
                    setattr(obj, key, None)
                else:
                    setattr(obj, key, value)

        return obj

    @classmethod
    def _from_xdatcar(
        cls,
        trajectory: Union['pymatgen.io.vasp.outputs.Xdatcar', list['pymatgen.io.vasp.outputs.Xdatcar']],
        specie: Union['pymatgen.core.periodic_table.Element', 'pymatgen.core.periodic_table.Specie'],
        time_step: VariableLikeType,
        step_skip: VariableLikeType,
        dtype: str | None = None,
        dt: VariableLikeType = None,
        dimension: str = 'xyz',
        distance_unit: sc.Unit = sc.units.angstrom,
        specie_indices: VariableLikeType = None,
        masses: VariableLikeType = None,
        progress: bool = True,
    ) -> 'Analyzer':
        """
        Constructs the necessary :py:mod:`kinisi` objects for analysis from a single or a list of
        :py:class:`pymatgen.io.vasp.outputs.Xdatcar` objects.

        :param trajectory: The :py:class:`pymatgen.io.vasp.outputs.Xdatcar` or list of these that should be parsed.
        :param specie: Specie to calculate diffusivity for as a String, e.g. :py:attr:`'Li'`.
        :param time_step: The input simulation time step, i.e., the time step for the molecular dynamics integrator.
            This must be given as a :py:mod:`scipp`-type scalar, and its unit is used for the time interval values.
        :param step_skip: Sampling frequency of the simulation trajectory, i.e., how many time steps exist between the
            output of the positions in the trajectory. Similar to the :py:attr:`time_step`, this parameter must be
            a :py:mod:`scipp` scalar. The units for this scalar should be dimensionless.
        :param dtype: If :py:attr:`trajectory` is a :py:class:`pymatgen.io.vasp.outputs.Xdatcar` object, this should
            be :py:attr:`None`. However, if a list of :py:class:`pymatgen.io.vasp.outputs.Xdatcar` objects is passed,
            then it is necessary to identify if these constitute a series of :py:attr:`consecutive` trajectories or
            a series of :py:attr:`identical` starting points with different random seeds, in which case the `dtype`
            should be either :py:attr:`consecutive` or :py:attr:`identical`.
        :param dt: Time intervals to calculate the displacements over. Optional, defaults to a :py:mod:`scipp` array
            ranging from the smallest interval (i.e., time_step * step_skip) to the full simulation length, with
            a step size the same as the smallest interval.
        :param dimension: Dimension/s to find the displacement along, this should be some subset of `'xyz'` indicating
            the axes of interest. Optional, defaults to `'xyz'`.
        :param distance_unit: The unit of distance in the simulation input. This should be a :py:mod:`scipp` unit and
            defaults to :py:attr:`sc.units.angstrom`.
        :param progress: Print progress bars to screen. Optional, defaults to :py:attr:`True`.
        """
        if dtype is None:
            p = PymatgenParser(
                structures=trajectory.structures,
                specie=specie,
                time_step=time_step,
                step_skip=step_skip,
                dt=dt,
                dimension=dimension,
                distance_unit=distance_unit,
                specie_indices=specie_indices,
                masses=masses,
                progress=progress,
            )
            return cls(p)
        elif dtype == 'identical':
            u = [
                PymatgenParser(
                    structures=f.structures,
                    specie=specie,
                    time_step=time_step,
                    step_skip=step_skip,
                    dt=dt,
                    dimension=dimension,
                    distance_unit=distance_unit,
                    specie_indices=specie_indices,
                    masses=masses,
                    progress=progress,
                )
                for f in trajectory
            ]
            p = u[0]
            p.displacements = sc.concat([i.displacements for i in u], 'particle')
            p._volume = sc.concat([i._volume for i in u], 'repeats')
            return cls(p)
        elif dtype == 'consecutive':
            structures = _flatten_list([x.structures for x in trajectory])
            p = PymatgenParser(
                structures=structures,
                specie=specie,
                time_step=time_step,
                step_skip=step_skip,
                dt=dt,
                dimension=dimension,
                distance_unit=distance_unit,
                specie_indices=specie_indices,
                masses=masses,
                progress=progress,
            )
            return cls(p)
        else:
            raise ValueError('The dtype specified was not recognised, please consult the kinisi documentation.')

    @classmethod
    def _from_universe(
        cls,
        trajectory: 'MDAnalysis.core.universe.Universe',
        specie: str,
        time_step: VariableLikeType,
        step_skip: VariableLikeType,
        dtype: str | None = None,
        dt: VariableLikeType = None,
        dimension: str = 'xyz',
        distance_unit: sc.Unit = sc.units.angstrom,
        specie_indices: VariableLikeType = None,
        masses: VariableLikeType = None,
        progress: bool = True,
    ) -> 'Analyzer':
        """
        Constructs the necessary :py:mod:`kinisi` objects for analysis from a
        :py:class:`MDAnalysis.core.universe.Universe` object.
        """
        if dtype is None:
            p = MDAnalysisParser(
                universe=trajectory,
                specie=specie,
                time_step=time_step,
                step_skip=step_skip,
                dt=dt,
                dimension=dimension,
                distance_unit=distance_unit,
                specie_indices=specie_indices,
                masses=masses,
                progress=progress,
            )
            return cls(p)
        elif dtype == 'identical':
            u = [
                MDAnalysisParser(
                    universe=f,
                    specie=specie,
                    time_step=time_step,
                    step_skip=step_skip,
                    dt=dt,
                    dimension=dimension,
                    distance_unit=distance_unit,
                    specie_indices=specie_indices,
                    masses=masses,
                    progress=progress,
                )
                for f in trajectory
            ]
            p = u[0]
            p.displacements = sc.concat([i.displacements for i in u], 'particle')
            p._volume = sc.concat([i._volume for i in u], 'repeats')
            return cls(p)
        else:
            raise ValueError('The dtype specified was not recognised, please consult the kinisi documentation.')

    @classmethod
    def _from_ase(
        cls,
        trajectory: Union['ase.io.trajectory.Trajectory', list['ase.io.trajectory.Trajectory']],
        specie: Union[str, 'ase.Atom', None],
        time_step: VariableLikeType,
        step_skip: VariableLikeType,
        dtype: str | None = None,
        dt: VariableLikeType = None,
        dimension: str = 'xyz',
        distance_unit: sc.Unit = sc.units.angstrom,
        specie_indices: VariableLikeType = None,
        masses: VariableLikeType = None,
        progress: bool = True,
    ) -> 'Analyzer':
        """
        Constructs the necessary :py:mod:`kinisi` objects for analysis from a single or a list of
        :py:class:`ase.io.trajectory.Trajectory` objects.
        """
        if dtype is None:
            p = ASEParser(
                atoms=trajectory,
                specie=specie,
                time_step=time_step,
                step_skip=step_skip,
                dt=dt,
                dimension=dimension,
                distance_unit=distance_unit,
                specie_indices=specie_indices,
                masses=masses,
                progress=progress,
            )
            return cls(p)
        elif dtype == 'identical':
            u = [
                ASEParser(
                    atoms=f,
                    specie=specie,
                    time_step=time_step,
                    step_skip=step_skip,
                    dt=dt,
                    dimension=dimension,
                    distance_unit=distance_unit,
                    specie_indices=specie_indices,
                    masses=masses,
                    progress=progress,
                )
                for f in trajectory
            ]
            p = u[0]
            p.displacements = sc.concat([i.displacements for i in u], 'particle')
            p._volume = sc.concat([i._volume for i in u], 'repeats')
            return cls(p)
        elif dtype == 'consecutive':
            structures = _flatten_list([x for x in trajectory])
            p = ASEParser(
                atoms=structures,
                specie=specie,
                time_step=time_step,
                step_skip=step_skip,
                dt=dt,
                dimension=dimension,
                distance_unit=distance_unit,
                specie_indices=specie_indices,
                masses=masses,
                progress=progress,
            )
            return cls(p)
        else:
            raise ValueError('The dtype specified was not recognised, please consult the kinisi documentation.')

    def posterior_predictive(
        self, n_posterior_samples: int = None, n_predictive_samples: int = 256, progress: bool = True
    ):
        """
        Sample the posterior predictive distribution of the mean-squared displacement in the diffusive regime.
        This requires that the relevant fit (e.g., :py:func:`diffusion`) has been run.

        :param n_posterior_samples: Number of samples to draw from the posterior distribution. Optional,
            defaults to the number of posterior samples available.
        :param n_predictive_samples: Number of random samples to draw for each posterior sample. Optional,
            defaults to :py:attr:`256`.
        :param progress: Whether to show the progress bar. Optional, defaults to :py:attr:`True`.

        :return: Samples from the posterior predictive distribution, as a :py:mod:`scipp` array with
            dimensions of `samples` (of length `n_posterior_samples * n_predictive_samples`) and `time interval`
            (the time intervals from `start_dt` onwards).
        """
        return self.diff.posterior_predictive(n_posterior_samples, n_predictive_samples, progress)

    @property
    def n_atoms(self) -> int:
        """
        :returns: The number of atoms in the trajectory.
        """
        return self.trajectory.displacements.sizes['particle']

    @property
    def intercept(self) -> sc.Variable:
        """
        :return: The intercept of the linear relationship.
        """
        return self.diff.intercept

    @property
    def dt(self) -> sc.Variable:
        """
        :return: The time intervals used for the mean-squared displacement.
        """
        return self.da.coords['time interval']

    @property
    def da(self) -> sc.DataArray:
        """
        :return: The mean-squared displacement data array.
        """
        return self._dg['da']

    @property
    def dg(self) -> sc.DataGroup:
        """
        :return: The data group containing the analysis information.
        """
        return self._dg


def _flatten_list(this_list: list) -> list:
    """
    Flatten nested lists.

    :param this_list: List to be flattened

    :return: Flattened list
    """
    return [item for sublist in this_list for item in sublist]
