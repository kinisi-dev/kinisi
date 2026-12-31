"""
Parsers for kinisi. This module is responsible for reading in input files from :py:mod:`pymatgen`,
:py:mod:`MDAnalysis`, and :py:mod:`ase`.
"""

# Copyright (c) kinisi developers.
# Distributed under the terms of the MIT License.
# author: Josh Dunn (jd15489), Andrew R. McCluskey (arm61), Harry Richardson (Harry-Rich) and Oskar G. Soulas (osoulas).

import importlib
from abc import abstractmethod

import numpy as np
import scipp as sc
from scipp.typing import VariableLikeType

from kinisi import __version__

from .due import Doi, due

DIMENSIONALITY = {
    'x': np.s_[0:1],
    'y': np.s_[1:2],
    'z': np.s_[2:3],
    'xy': np.s_[:2],
    'xz': np.s_[::2],
    'yz': np.s_[1:],
    'xyz': np.s_[:],
    b'x': np.s_[0:1],
    b'y': np.s_[1:2],
    b'z': np.s_[2:3],
    b'xy': np.s_[:2],
    b'xz': np.s_[::2],
    b'yz': np.s_[1:],
    b'xyz': np.s_[:],
}

# Single letter labels to be used as subscripts for dimensions of scipp arrays in einsums.
EINSUM_DIMENSIONS = {
    'time': 't',
    'particle': 'a',
    'image': 'i',
    'row': 'r',
    'column': 'c',
}


class Parser:
    """
    The base class for object parsing. This is not normally used directly; the format-specific
    parsers (:py:class:`kinisi.ase.ASEParser`, :py:class:`kinisi.mdanalysis.MDAnalysisParser` and
    :py:class:`kinisi.pymatgen.PymatgenParser`) read a trajectory and pass the result to this class.

    :param coords: Fractional coordinates of all atoms, as a :py:mod:`scipp` array with dimensions of
        `time`, `particle`, and `dimension`.
    :param latt: Lattice matrices for each frame, as a :py:mod:`scipp` array with dimensions of `time`,
        `dimension1`, and `dimension2` and a unit of length.
    :param time_step: The input simulation time step, i.e., the time step for the molecular dynamics integrator.
        This must be given as a :py:mod:`scipp`-type scalar, and its unit is used for the time interval values.
    :param step_skip: Sampling frequency of the simulation trajectory, i.e., how many time steps exist between the
        output of the positions in the trajectory. Similar to the :py:attr:`time_step`, this parameter must be
        a :py:mod:`scipp` scalar. The units for this scalar should be dimensionless.
    :param dt: Time intervals to calculate the displacements over. Optional, defaults to a :py:mod:`scipp` array
        ranging from the smallest interval (i.e., time_step * step_skip) to the full simulation length, with
        a step size the same as the smallest interval.
    :param specie_indices: Indices of the atoms to calculate the diffusivity for, as a :py:mod:`scipp` array.
        A 1D array with dimension `particle` selects individual atoms. A 2D array with dimensions `particle` and
        `atoms in particle` groups atoms into molecules, and the centre of mass of each molecule is used.
    :param drift_indices: Indices of the atoms used for drift correction (typically the framework). Optional,
        defaults to all atoms that are not in :py:attr:`specie_indices`.
    :param masses: Masses used to weight the centre of mass of each molecule. Optional, defaults to `None`,
        in which case all atoms are weighted equally. If used, this should be a 1D :py:mod:`scipp` array with
        dimension `atoms in particle`.
    :param dimension: Dimension/s to find the displacement along, this should be some subset of `'xyz'` indicating
        the axes of interest. Optional, defaults to `'xyz'`.
    """

    def __init__(
        self,
        coords: VariableLikeType,
        latt: VariableLikeType,
        time_step: VariableLikeType,
        step_skip: VariableLikeType,
        dt: VariableLikeType = None,
        specie_indices: VariableLikeType = None,
        drift_indices: VariableLikeType = None,
        masses: VariableLikeType = None,
        dimension: str = 'xyz',
    ):
        self.time_step = time_step
        self.step_skip = step_skip
        self._dimension = dimension
        self.dt = dt

        self.dt_index = self.create_integer_dt(coords, time_step, step_skip)

        if not isinstance(specie_indices, sc.Variable):
            raise TypeError('Unrecognized type for specie_indices, specie_indices must be a scipp VariableLikeType')
        else:
            if len(specie_indices.dims) == 1:
                indices = specie_indices
            else:
                coords, indices, drift_indices = get_molecules(coords, specie_indices, masses)
        if drift_indices is None:
            drift_indices = sc.array(
                dims=['particle'], values=[x for x in range(coords.sizes['particle']) if x not in specie_indices]
            )

        self.indices = indices
        self.drift_indices = drift_indices
        self._coords = coords

        if is_orthorhombic(latt):
            disp = self.orthorhombic_calculate_displacements(coords, latt)
        else:
            disp = self.non_orthorhombic_calculate_displacements(coords, latt)
        self._disp = disp
        drift_corrected = self.correct_drift(disp)

        self._slice = DIMENSIONALITY[dimension.lower()]
        drift_corrected = drift_corrected['dimension', self._slice]
        self.dimensionality = drift_corrected.sizes['dimension'] * sc.units.dimensionless

        self.displacements = drift_corrected['particle', indices]
        self._volume = (
            np.mean([np.abs(np.linalg.det(latt.values[i])) for i in range(latt.sizes['time'])]) * latt.unit**3
        )

    def _to_datagroup(self, hdf5=True) -> sc.DataGroup:
        """
        Convert the :py:class:`Parser` object to a :py:mod:`scipp` DataGroup.
        :param hdf5: If `True`, incompatible classes will be converted for saving to HDF5.
        :return: A :py:mod:`scipp` DataGroup representing the :py:class:`Parser` object.
        """
        group = self.__dict__.copy()
        if hdf5:
            group.pop('_slice')
        group['__class__'] = f'{self.__class__.__module__}.{self.__class__.__name__}'
        return sc.DataGroup(group)

    @classmethod
    def _from_datagroup(cls, datagroup) -> 'Parser':
        """
        Convert a :py:mod:`scipp` DataGroup back to a :py:class:`Parser` object.
        :return: A :py:class:`Parser` object.
        """
        class_path = str(datagroup['__class__'])
        module_name, class_name = class_path.rsplit('.', 1)
        module = importlib.import_module(module_name)
        klass = getattr(module, class_name)

        obj = klass.__new__(klass)

        for key, value in datagroup.items():
            if key != '__class__':
                setattr(obj, key, value)
        if not hasattr(obj, '_slice'):
            obj._slice = DIMENSIONALITY[obj._dimension.lower()]

        return obj

    def create_integer_dt(
        self,
        coords: VariableLikeType,
        time_step: VariableLikeType,
        step_skip: VariableLikeType,
    ) -> VariableLikeType:
        """
        Create an integer time interval from the given time intervals (and if necessary the time interval object).
        Also checks that the time intervals provided in the dt parameter are a valid subset of the simulation time
        intervals.

        :param coords: The fractional coordinates of the atoms in the trajectory. This should be a :py:mod:`scipp`
            array type object with dimensions of 'particle', 'time', and 'dimension'.
        :param time_step: The input simulation time step, i.e., the time step for the molecular dynamics integrator.
            This must be given as a :py:mod:`scipp`-type scalar, and its unit is used for the time interval values.
        :param step_skip: Sampling frequency of the simulation trajectory, i.e., how many time steps exist between the
            output of the positions in the trajectory. Similar to the :py:attr:`time_step`, this parameter must be
            a :py:mod:`scipp` scalar. The units for this scalar should be dimensionless.

        :raises ValueError: If the time intervals provided in the dt parameter are not a subset of the time intervals
            present in the simulation, based on the time_step and step_skip parameters and number of snapshots
            in the trajectory.

        :return: The integer time intervals as a :py:mod:`scipp` array with dimensions of 'time interval'.
        """
        dt_all = sc.arange(start=1, stop=coords.sizes['time'], step=1, dim='time interval') * time_step * step_skip
        if self.dt is not None:
            self.dt = sc.to_unit(self.dt, dt_all.unit)
            if not is_subset_approx(self.dt.values, dt_all.values):
                raise ValueError(
                    'The time intervals provided in the dt parameter are not a subset of the time intervals '
                    'present in the simulation, based on the time_step and step_skip parameters and number of '
                    'snapshots in the trajectory.'
                )
        else:
            dt_index = sc.arange(start=1, stop=coords.sizes['time'], step=1, dim='time interval')
            self.dt = dt_index * time_step * step_skip

        dt_index = sc.round(self.dt / (time_step * step_skip)).astype(int)
        return dt_index

    @staticmethod
    @due.dcite(
        Doi('10.1021/acs.jctc.3c00308'),
        path='kinisi.parser.Parser.orthorhombic_calculate_displacements',
        description='Uses the TOR scheme to find the unwrapped displacements of the atoms in the trajectory.',
        version=__version__,
    )
    def orthorhombic_calculate_displacements(coords: VariableLikeType, lattice: VariableLikeType) -> VariableLikeType:
        """
        Calculate the absolute displacements of the atoms in the trajectory, when the cell is orthorhombic on all frames.

        :param coords: The fractional coordinates of the atoms in the trajectory. This should be a :py:mod:`scipp`
            array type object with dimensions of 'particle', 'time', and 'dimension'.
        :param lattice: A series of matrices that describe the lattice in each step in the trajectory.
            A :py:mod:`scipp` array with dimensions of 'time', 'dimension1', and 'dimension2'.

        :return: The absolute displacements of the atoms in the trajectory.
        """
        lattice_inv = np.linalg.inv(lattice.values)
        wrapped = sc.array(
            dims=coords.dims,
            values=np.einsum('jik,jkl->jil', coords.values, lattice.values),
            unit=lattice.unit,
        )
        wrapped_diff = sc.array(
            dims=['obs'] + list(coords.dims[1:]),
            values=(wrapped['time', 1:] - wrapped['time', :-1]).values,
            unit=lattice.unit,
        )
        diff_diff = sc.array(
            dims=wrapped_diff.dims,
            values=np.einsum(
                'jik,jkl->jil',
                np.floor(np.einsum('jik,jkl->jil', wrapped_diff.values, lattice_inv[1:]) + 0.5),
                lattice.values[1:],
            ),
            unit=lattice.unit,
        )
        unwrapped_diff = wrapped_diff - diff_diff
        return sc.cumsum(unwrapped_diff, 'obs')

    @staticmethod
    def non_orthorhombic_calculate_displacements(
        coords: VariableLikeType, lattice: VariableLikeType
    ) -> VariableLikeType:
        """
        Calculate the absolute displacements of the atoms in the trajectory, when a non-orthorhombic cell is used.
            This is done by finding the minimum cartesian displacement vector, from its 8 periodic images. This
            ensures that triclinic cells are treated correctly.

        :param coords: The fractional coordinates of the atoms in the trajectory. This should be a :py:mod:`scipp`
            array type object with dimensions of 'particle', 'time', and 'dimension'.
        :param lattice: A series of matrices that describe the lattice in each step in the trajectory.
            A :py:mod:`scipp` array with dimensions of 'time', 'row', and 'column'.

        :return: The absolute displacements of the atoms in the trajectory.
        """
        diff = np.diff(coords.values, axis=0)
        images = np.tile(
            [[0, 0, 0], [-1, 0, 0], [-1, -1, 0], [0, -1, 0], [0, 0, -1], [-1, 0, -1], [-1, -1, -1], [0, -1, -1]],
            (diff.shape[0], diff.shape[1], 1, 1),
        )

        diff[diff < 0] += 1
        images = images + diff[..., np.newaxis, :]

        cart_images = np.einsum('taid,tdc->taic', images, lattice.values[1:])
        image_disps = np.linalg.norm(cart_images, axis=-1)
        min_index = np.argmin(image_disps, axis=-1)

        min_vectors = cart_images[np.arange(images.shape[0])[:, None], np.arange(images.shape[1])[None, :], min_index]
        min_vectors = sc.array(dims=['obs'] + list(coords.dims[1:]), values=min_vectors, unit=lattice.unit)
        disps = sc.cumsum(min_vectors, 'obs')

        return disps

    def correct_drift(self, disp: VariableLikeType) -> VariableLikeType:
        """
        Perform drift correction, such that the displacement is calculated normalised to any framework drift.

        :param disp: Displacements for all atoms in the simulation. A :py:mod:`scipp` array with dimensions
            of `obs`, `particle` and `dimension`.

        :return: Displacements corrected to account for drift of a framework.
        """
        if self.drift_indices.size > 0:
            return disp - sc.mean(disp['particle', self.drift_indices.values], 'particle')
        else:
            return disp

    @abstractmethod
    def get_indices(self, structure, specie):
        pass

    @abstractmethod
    def get_drift_indices(self, structure, specie_indices):
        pass

    def get_specie_and_drift_indices(self, specie, specie_indices, drift_indices, structure):
        match (specie, specie_indices, drift_indices):
            case (None, None, _):
                raise TypeError(
                    'Must specify specie or specie_indices, as str or scipp Variable and scipp Variable, respectively.'
                )
            case (str() | list() | sc.Variable(), sc.Variable(), _):
                raise TypeError('Must only specify specie or specie_indices.')
            case (
                str() | list() | sc.Variable(),
                None,
                None,
            ):  # Automatic specie_indices, with automatic drift correction
                specie_indices, drift_indices = self.get_indices(structure, specie)
            case (
                str() | list() | sc.Variable(),
                None,
                sc.Variable(),
            ):  # Automatic specie_indices, with manual drift correction
                specie_indices, _ = self.get_indices(structure, specie)
            case (None, sc.Variable(), None):  # Manual specie_indices, with automatic drift correction
                drift_indices = self.get_drift_indices(structure, specie_indices)
            case (None, sc.Variable(), sc.Variable()):  # Manual specie_indices, with manual drift correction
                pass

        return specie_indices, drift_indices

    @property
    def coords(self):
        """
        Coordinates of 'atoms', this may be the raw coordinates parsed or centres of mass/geometry.
        """
        return self._coords

    @property
    def disp(self):
        """
        Atom displacements, without drift correction.
        """
        return self._disp


def get_molecules(
    coords: VariableLikeType,
    indices: VariableLikeType,
    masses: VariableLikeType,
) -> tuple[VariableLikeType, VariableLikeType, VariableLikeType]:
    """
    Replace the atoms in each molecule with the molecule's centre of mass, for use when :py:attr:`specie_indices`
    groups atoms into molecules. The atoms that are not in any molecule are kept, after the centres of mass, and
    are used for drift correction.

    :param coords: Fractional coordinates for all atoms, with dimensions of `time`, `particle`, and `dimension`.
    :param indices: Indices of the atoms in each molecule, with dimensions of `particle` and `atoms in particle`.
    :param masses: Masses used to weight the centre of mass, with dimension `atoms in particle`. If `None`, all
        atoms are weighted equally.

    :return: Tuple containing: the new fractional coordinates (centres of mass followed by the remaining atoms),
        the indices of the centres of mass, and the indices of the remaining atoms (used for drift correction).
    """
    drift_indices = []

    if set(indices.dims) != {'particle', 'atoms in particle'}:
        raise ValueError("indices must contain only 'particle' and 'atoms in particle' as dimensions.")

    n_molecules = indices.sizes['particle']

    for i in range(coords.sizes['particle']):
        if i not in indices.values:
            drift_indices.append(i)
    if masses is None:
        weights = sc.ones_like(indices)
    else:
        if 'atoms in particle' not in masses.dims:
            raise ValueError("masses must contain 'atoms in particle' as dimensions.")
        if masses.sizes['atoms in particle'] != indices.sizes['atoms in particle']:
            raise ValueError('Masses must be the same length as a molecule or particle group')
        weights = masses.copy()

    new_s_coords = _calculate_centers_of_mass(coords, weights, indices)

    if coords.dtype == np.float32:
        # MDAnalysis uses float32, so we need to convert to float32 to avoid concat error
        new_s_coords = new_s_coords.astype(np.float32)

    new_coords = sc.concat([new_s_coords, coords['particle', drift_indices]], 'particle')
    new_indices = sc.Variable(dims=['particle'], values=list(range(n_molecules)))
    new_drift_indices = sc.Variable(
        dims=['particle'],
        values=list(range(n_molecules, n_molecules + len(drift_indices))),
    )

    return new_coords, new_indices, new_drift_indices


@due.dcite(
    Doi('10.1063/5.0260928'),
    path='kinisi.pymatgen._calculate_centers_of_mass',
    description='Calculates the weighted molecular centre of mass using the pseudo-center of mass recentering method.',
    version=__version__,
)
def _calculate_centers_of_mass(
    coords: VariableLikeType,
    weights: VariableLikeType,
    indices: VariableLikeType,
) -> VariableLikeType:
    """
    Calculates the weighted molecular centre of mass based on chosen weights and indices as per DOI: 10.1063/5.0260928.
    The method uses the pseudo centre of mass recentering method for efficient centre of mass calculation

    :param coords: array of fractional coordinates these should be dimensionless
    :param weights: 1D array of weights of elements within molecule
    :param indices: Scipp array of indices for the atoms in the molecules in the trajectory,
        this must include 2 dimensions 'particle' - The final number of desired atoms and 'atoms in particle' - the number of atoms in each molecule

     :return: Array containing coordinates of centres of mass of molecules
    """
    s_coords = sc.fold(coords['particle', indices.values.flatten()], 'particle', dims=indices.dims, shape=indices.shape)
    theta = s_coords * (2 * np.pi * (sc.units.rad))
    xi = sc.cos(theta)
    zeta = sc.sin(theta)
    dims_id = 'atoms in particle'
    xi_bar = (weights * xi).sum(dim=dims_id) / weights.sum(dim=dims_id)
    zeta_bar = (weights * zeta).sum(dim=dims_id) / weights.sum(dim=dims_id)
    theta_bar = sc.atan2(y=-zeta_bar, x=-xi_bar) + np.pi * sc.units.rad
    new_s_coords = theta_bar / (2 * np.pi * (sc.units.rad))

    pseudo_com_recentering = (s_coords - (new_s_coords + 0.5)) % 1
    com_pseudo_space = (weights * pseudo_com_recentering).sum(dim=dims_id) / weights.sum(dim=dims_id)
    corrected_com = (com_pseudo_space + (new_s_coords + 0.5)) % 1

    return corrected_com


def is_subset_approx(B: np.ndarray, A: np.ndarray, tol: float = 1e-9) -> bool:
    """
    Check if all elements in B are approximately equal to any element in A within a tolerance.
    This is useful for comparing floating-point numbers where exact equality is not feasible.

    :param B: The array to check if it is a subset of A.
    :param A: The array to check against.
    :param tol: The tolerance for comparison. Default is 1e-9.

    :return: True if all elements in B are approximately equal to any element in A, False otherwise.
    """
    return all(any(abs(a - b) < tol for a in A) for b in B)


def is_orthorhombic(latt: VariableLikeType) -> bool:
    """
    Check if trajectory is always orthorhombic.

    This function works by flattening each frames lattice vectors,
    then checking which are close to 0, and counting how many return True.
    If the cell is orthorhombic, only 3 elements, of 9, should be nonzero, leaving 6.
    Hence, count_nonzero should equal 6 on every element to return true.
    This does not measure lattice angles and so all vectors must be aligned with axes
    to return true.

    :param latt: a :py:mod:`scipp` array with dimensions `time`,`dimension1`, and `dimension2`.

    :return: True if lattice vectors are orthorhombic for all trajectory frames.
    """
    return np.all(np.count_nonzero(np.isclose(latt.values.reshape(-1, 9), 0), axis=-1) == 6)
