# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""Lennard-Jones interaction between the QM region and the MM atoms."""

__author__ = "Joao Morado"
__email__ = "joaomorado@gmail.com"

__all__ = ["LennardJones"]

import math as _math

import numpy as _np
import torch as _torch

from torch import Tensor
from typing import Tuple, Optional

from .._utils import _det, _is_periodic, _switching_function


class LennardJones(_torch.nn.Module):
    """
    Lennard-Jones 12-6 energy between the atoms of a batch of QM systems and
    the MM atoms, with Lorentz-Berthelot combining rules, an optional cutoff
    with a switching function, and an optional long-range correction.

    The Lennard-Jones parameters of the QM atoms can be derived from the
    properties predicted by EMLEBase: get_dispersion_coefficients gives the
    dispersion coefficients and get_parameters the Lennard-Jones parameters.
    Optionally, fold_polar_h_c6 moves part of the dispersion coefficients
    of the polar hydrogens to the atoms they are bonded to. All quantities
    are in atomic units.
    """

    def __init__(
        self,
        cutoff=None,
        switch_distance=None,
        sigma_env=None,
        epsilon_env=None,
        polar_h_fold=None,
        polar_h_partners=None,
        dtype=None,
    ):
        """
        Constructor.

        Parameters
        ----------

        cutoff: float
            The cutoff distance in Bohr. Pairs beyond the cutoff do not
            contribute to the energy. If None, all pairs are included.

        switch_distance: float
            The distance in Bohr at which the switching function starts. The
            pair energies are scaled by a quintic polynomial that goes from
            one at this distance to zero at the cutoff. If None, the energy
            is truncated at the cutoff. Requires 'cutoff'.

        sigma_env: List[float], Tuple[float], numpy.ndarray, torch.Tensor (N_ENV,)
            The Lennard-Jones sigma, in Bohr, of all MM atoms of the system,
            i.e. excluding the QM region. Used for the long-range correction,
            which is added when a cell is passed to the forward method.
            Requires 'cutoff' and 'epsilon_env'.

        epsilon_env: List[float], Tuple[float], numpy.ndarray, torch.Tensor (N_ENV,)
            The Lennard-Jones epsilon, in Hartree, of all MM atoms of the
            system. Atoms with a zero epsilon are ignored.

        polar_h_fold: float, List[float], Tuple[float], numpy.ndarray, torch.Tensor
            The fraction of its dispersion coefficient that a polar hydrogen
            keeps in fold_polar_h_c6, between zero and one. Either a single
            value or one value for each element of 'polar_h_partners'. If
            None, the dispersion coefficients are not changed.

        polar_h_partners: List[int], Tuple[int], numpy.ndarray, torch.Tensor
            The atomic numbers of the elements whose bonded hydrogens are
            polar. If None, nitrogen and oxygen are used. Requires
            'polar_h_fold'.

        dtype: torch.dtype
            The data type to use for floating point tensors.
        """

        # Call the base class constructor.
        super().__init__()

        if dtype is not None:
            if not isinstance(dtype, _torch.dtype):
                raise TypeError("'dtype' must be of type 'torch.dtype'")
        else:
            dtype = _torch.get_default_dtype()

        if cutoff is not None:
            if not isinstance(cutoff, (int, float)):
                raise TypeError("'cutoff' must be of type 'float'")
            cutoff = float(cutoff)
            if cutoff <= 0.0:
                raise ValueError("'cutoff' must be positive")

        if switch_distance is not None:
            if not isinstance(switch_distance, (int, float)):
                raise TypeError("'switch_distance' must be of type 'float'")
            switch_distance = float(switch_distance)
            if cutoff is None:
                raise ValueError("'switch_distance' requires 'cutoff'")
            if not 0.0 < switch_distance < cutoff:
                raise ValueError(
                    "'switch_distance' must be positive and less than 'cutoff'"
                )

        if (sigma_env is None) != (epsilon_env is None):
            raise ValueError("'sigma_env' and 'epsilon_env' must be specified together")

        # The unique Lennard-Jones types of the environment and the number of
        # atoms of each type, so that the cost of the long-range correction
        # does not depend on the size of the system.
        sigma = _torch.empty(0, dtype=dtype)
        epsilon = _torch.empty(0, dtype=dtype)
        count = _torch.empty(0, dtype=dtype)
        if sigma_env is not None:
            if cutoff is None:
                raise ValueError("'sigma_env' and 'epsilon_env' require 'cutoff'")
            sigma_env = _torch.as_tensor(sigma_env, dtype=dtype).detach().cpu()
            epsilon_env = _torch.as_tensor(epsilon_env, dtype=dtype).detach().cpu()
            if sigma_env.ndim != 1 or sigma_env.shape != epsilon_env.shape:
                raise ValueError(
                    "'sigma_env' and 'epsilon_env' must be one-dimensional "
                    "and of the same length"
                )
            if bool(_torch.any(epsilon_env < 0)):
                raise ValueError("'epsilon_env' must not be negative")
            types = _torch.stack((sigma_env, epsilon_env), dim=1)
            types, count = _torch.unique(
                types[epsilon_env > 0], dim=0, return_counts=True
            )
            sigma = types[:, 0].contiguous()
            epsilon = types[:, 1].contiguous()
            count = count.to(dtype)

        if polar_h_partners is not None and polar_h_fold is None:
            raise ValueError("'polar_h_partners' requires 'polar_h_fold'")

        # The elements with polar hydrogens and the square root of the
        # fraction of the dispersion coefficient kept by their hydrogens.
        partners = _torch.empty(0, dtype=_torch.int64)
        sqrt_fold = _torch.empty(0, dtype=dtype)
        if polar_h_fold is not None:
            if polar_h_partners is None:
                polar_h_partners = [7, 8]
            partners = _torch.atleast_1d(
                _torch.as_tensor(polar_h_partners, dtype=_torch.int64).detach().cpu()
            )
            fold = _torch.as_tensor(polar_h_fold, dtype=_torch.float64).detach().cpu()
            if fold.ndim > 1 or (fold.ndim == 1 and fold.shape != partners.shape):
                raise ValueError(
                    "'polar_h_fold' must be a single value or one value for "
                    "each element of 'polar_h_partners'"
                )
            if not bool(_torch.all((fold >= 0.0) & (fold <= 1.0))):
                raise ValueError("'polar_h_fold' must be between zero and one")
            sqrt_fold = _torch.sqrt(fold).expand(partners.shape).to(dtype).contiguous()

        self.register_buffer("_sigma_env", sigma)
        self.register_buffer("_epsilon_env", epsilon)
        self.register_buffer("_count_env", count)
        self.register_buffer("_polar_h_partners", partners)
        self.register_buffer("_polar_h_sqrt_fold", sqrt_fold)

        # The bonds of the QM region, see set_polar_h_bonds.
        self._use_polar_h_bonds = False
        self._polar_h_max_index = -1
        self.register_buffer("_polar_h_bonds", _torch.empty(0, 2, dtype=_torch.int64))

        # Store the cutoff and the fraction of it over which the switching
        # function is applied.
        self._use_cutoff = cutoff is not None
        self._use_switch = switch_distance is not None
        self._cutoff = 0.0
        self._switch_width = 0.0
        if cutoff is not None:
            self._cutoff = cutoff
        if cutoff is not None and switch_distance is not None:
            self._switch_width = 1.0 - switch_distance / cutoff

        # Store the radial integrals of the long-range correction.
        self._integral6 = 0.0
        self._integral12 = 0.0
        if cutoff is not None:
            self._integral6, self._integral12 = self._get_tail_integrals(
                cutoff, switch_distance
            )

    @staticmethod
    def get_dispersion_coefficients(c6: Tensor, alpha: Tensor) -> Tensor:
        """
        Calculate the atomic dispersion coefficients from the atomic XDM
        moments and isotropic polarizabilities, C6_i = 0.5 * c6_i * alpha_i.

        Parameters
        ----------

        c6: torch.Tensor (N_BATCH, N_QM_ATOMS)
            The XDM exchange-hole dipole moments <M1^2> in atomic units, as
            returned by EMLEBase.get_dispersion_parameters.

        alpha: torch.Tensor (N_BATCH, N_QM_ATOMS)
            The isotropic atomic polarizabilities in Bohr^3, as returned by
            EMLEBase.get_isotropic_polarizabilities_thole.

        Returns
        -------

        result: torch.Tensor (N_BATCH, N_QM_ATOMS)
            The atomic dispersion coefficients in Hartree Bohr^6.
        """
        return 0.5 * c6 * alpha

    def set_polar_h_bonds(self, bonds):
        """
        Set the bonds of the QM region, which are used by fold_polar_h_c6 to
        find the polar hydrogens. An empty list means there are no bonds.
        Call this method before converting the module to TorchScript.

        Parameters
        ----------

        bonds: List[Tuple[int, int]], numpy.ndarray, torch.Tensor (N_BONDS, 2)
            The indices of the atoms of each bond, within the QM region.
        """
        bonds = _torch.as_tensor(bonds, dtype=_torch.int64).detach()
        if bonds.numel() == 0:
            bonds = _torch.empty(0, 2, dtype=_torch.int64)
        if bonds.ndim != 2 or bonds.shape[1] != 2:
            raise ValueError("'bonds' must have shape (N_BONDS, 2)")
        if bool(_torch.any(bonds < 0)):
            raise ValueError("'bonds' must not contain negative indices")
        self._polar_h_bonds = bonds.to(self._polar_h_bonds.device)
        self._use_polar_h_bonds = True

        # Store the largest index, so that the bonds can be checked against
        # the size of the QM region without reading the tensor.
        self._polar_h_max_index = -1
        if bonds.numel() > 0:
            self._polar_h_max_index = int(bonds.max())

    def _get_polar_h(self, atomic_numbers: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Internal method, finds the polar hydrogens, i.e. the hydrogens that
        are bonded to an atom of one of the elements in 'polar_h_partners',
        and the atoms they are bonded to.

        The bonds must be supplied with set_polar_h_bonds.

        Parameters
        ----------

        atomic_numbers: torch.Tensor (N_BATCH, N_QM_ATOMS)
            Atomic numbers of QM atoms. Padded atoms have atomic number zero.

        Returns
        -------

        result: (torch.Tensor (N_BATCH, N_QM_ATOMS), torch.Tensor (N_BATCH, N_QM_ATOMS))
            The mask of the polar hydrogens and, for each of them, the index
            of the atom it is bonded to.
        """
        if not self._use_polar_h_bonds:
            raise ValueError(
                "Polar hydrogen redistribution requires the QM bonds. "
                "Call set_polar_h_bonds (an empty list is allowed)."
            )
        if self._polar_h_bonds.shape[0] == 0:
            # There are no polar hydrogens without bonds.
            is_polar = atomic_numbers < 0
            partner = _torch.zeros_like(atomic_numbers)
        else:
            if self._polar_h_max_index >= atomic_numbers.shape[1]:
                raise ValueError(
                    "The bonds set with set_polar_h_bonds contain an index "
                    "that is not in the QM region"
                )

            # Each bond in both directions: a candidate hydrogen and the
            # atom that it is bonded to.
            index_h = self._polar_h_bonds.flatten()
            index_x = self._polar_h_bonds.flip([1]).flatten()
            z_x = atomic_numbers[:, index_x]
            is_polar_bond = (atomic_numbers[:, index_h] == 1) & (
                z_x.unsqueeze(-1) == self._polar_h_partners
            ).any(dim=-1)

            # Assign the bonds to the atoms.
            atoms = _torch.arange(atomic_numbers.shape[1], device=index_h.device)
            is_polar_bond = is_polar_bond.unsqueeze(2) & (index_h.unsqueeze(1) == atoms)
            is_polar = is_polar_bond.any(dim=1)
            partner = (is_polar_bond * index_x.unsqueeze(1)).amax(dim=1)

        return is_polar, partner

    @_torch.jit.export
    def fold_polar_h_c6(self, C6: Tensor, atomic_numbers: Tensor) -> Tensor:
        """
        Move part of the dispersion coefficient of each polar hydrogen to
        the atom it is bonded to (Cole et al., J. Chem. Theory Comput. 12,
        2312 (2016)). A hydrogen H bonded to an atom X of one of the
        elements in 'polar_h_partners' keeps the fraction f of its
        dispersion coefficient given by 'polar_h_fold':

            sqrt(C6_X) <- sqrt(C6_X) + (1 - sqrt(f)) * sqrt(C6_H)
            sqrt(C6_H) <- sqrt(f) * sqrt(C6_H)

        which conserves the sum of sqrt(C6) over the atoms. The dispersion
        coefficients are returned unchanged if the module was created
        without 'polar_h_fold'.

        The polar hydrogens are found from the bonds set with
        set_polar_h_bonds. Bond information is required when redistribution
        is enabled.

        Parameters
        ----------

        C6: torch.Tensor (N_BATCH, N_QM_ATOMS)
            The atomic dispersion coefficients in Hartree Bohr^6 (see
            get_dispersion_coefficients).

        atomic_numbers: torch.Tensor (N_BATCH, N_QM_ATOMS)
            Atomic numbers of QM atoms. Padded atoms have atomic number zero.

        Returns
        -------

        result: torch.Tensor (N_BATCH, N_QM_ATOMS)
            The atomic dispersion coefficients in Hartree Bohr^6.
        """
        if self._polar_h_sqrt_fold.shape[0] == 0:
            return C6

        mask = atomic_numbers > 0
        is_polar, partner = self._get_polar_h(atomic_numbers)

        # The square root of the fraction kept by each polar hydrogen, which
        # depends on the element of the atom it is bonded to.
        z_x = _torch.gather(atomic_numbers, 1, partner)
        is_partner = z_x.unsqueeze(-1) == self._polar_h_partners
        sqrt_fold = (is_partner * self._polar_h_sqrt_fold.to(C6.dtype)).sum(dim=-1)

        # Padded atoms have a zero dispersion coefficient, and so can atoms
        # of the QM region. They are given a unit value, so that the square
        # root has a finite gradient.
        zeros = _torch.zeros_like(C6)
        nonzero = mask & (C6 > 0)
        sqrt_C6 = _torch.sqrt(_torch.where(nonzero, C6, _torch.ones_like(C6)))
        sqrt_C6 = _torch.where(nonzero, sqrt_C6, zeros)

        moved = _torch.where(is_polar, (1.0 - sqrt_fold) * sqrt_C6, zeros)
        sqrt_C6 = _torch.where(is_polar, sqrt_fold * sqrt_C6, sqrt_C6)

        return sqrt_C6.scatter_add(1, partner, moved) ** 2

    @staticmethod
    def get_parameters(
        C6: Tensor, alpha: Tensor, sigma_scale: Tensor, mask: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        Calculate the Lennard-Jones parameters of the QM atoms from their
        dispersion coefficients and isotropic polarizabilities.

        The van der Waals radius of an atom is taken from its polarizability,
        R_i = 2.54 * alpha_i^(1/7) in atomic units (Fedorov et al., Phys. Rev.
        Lett. 121, 183401 (2018)), and can be scaled. The minimum of the
        potential is placed at r_min_i = 2 * R_i * sigma_scale_i, and the well
        depth follows from the dispersion coefficient,
        4 * epsilon_i * sigma_i^6 = C6_i:

            sigma_i = r_min_i / 2^(1/6)
            epsilon_i = C6_i / (2 * r_min_i^6)

        Parameters
        ----------

        C6: torch.Tensor (N_BATCH, N_QM_ATOMS)
            The atomic dispersion coefficients in Hartree Bohr^6 (see
            get_dispersion_coefficients).

        alpha: torch.Tensor (N_BATCH, N_QM_ATOMS)
            The isotropic atomic polarizabilities in Bohr^3.

        sigma_scale: torch.Tensor (N_BATCH, N_QM_ATOMS)
            The scaling factors of the van der Waals radii.

        mask: torch.Tensor (N_BATCH, N_QM_ATOMS)
            Mask of the QM atoms, True for real atoms and False for padding.

        Returns
        -------

        result: (torch.Tensor (N_BATCH, N_QM_ATOMS), torch.Tensor (N_BATCH, N_QM_ATOMS))
            The Lennard-Jones sigma in Bohr and epsilon in Hartree. Both are
            zero for padded atoms.
        """
        rvdw_prefactor = 2.54
        rvdw_exponent = 1.0 / 7.0

        # Padded atoms get a unit polarizability and scaling factor, so that
        # the power and the division below have finite gradients.
        alpha = _torch.where(mask, alpha, _torch.ones_like(alpha))
        sigma_scale = _torch.where(mask, sigma_scale, _torch.ones_like(sigma_scale))

        rmin = 2.0 * rvdw_prefactor * alpha**rvdw_exponent * sigma_scale
        sigma = rmin / 2.0 ** (1.0 / 6.0)
        epsilon = C6 / (2.0 * rmin**6)

        zeros = _torch.zeros_like(sigma)
        return _torch.where(mask, sigma, zeros), _torch.where(mask, epsilon, zeros)

    def forward(
        self,
        xyz_qm: Tensor,
        xyz_mm: Tensor,
        sigma_qm: Tensor,
        epsilon_qm: Tensor,
        sigma_mm: Tensor,
        epsilon_mm: Tensor,
        mask_qm: Tensor,
        cell: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute the Lennard-Jones energy between the QM and the MM atoms.

        The parameters of a pair are sigma_ij = (sigma_i + sigma_j) / 2 and
        epsilon_ij = sqrt(epsilon_i * epsilon_j). A pair contributes only if
        the QM atom is not a padded atom and both atoms have a positive
        epsilon, so MM sites without Lennard-Jones parameters and padded MM
        atoms are given a zero epsilon. An epsilon that is not a number
        is not treated as zero and gives an energy that is not a number.

        Pair distances use the supplied positions. The long-range
        correction is added if a cell is passed and the module was created
        with a cutoff and environment parameters.

        Parameters
        ----------

        xyz_qm: torch.Tensor (N_BATCH, N_QM_ATOMS, 3)
            Positions of QM atoms in Bohr.

        xyz_mm: torch.Tensor (N_BATCH, N_MM_ATOMS, 3)
            Positions of MM atoms in Bohr.

        sigma_qm: torch.Tensor (N_BATCH, N_QM_ATOMS)
            Lennard-Jones sigma of the QM atoms in Bohr.

        epsilon_qm: torch.Tensor (N_BATCH, N_QM_ATOMS)
            Lennard-Jones epsilon of the QM atoms in Hartree.

        sigma_mm: torch.Tensor (N_BATCH, N_MM_ATOMS)
            Lennard-Jones sigma of the MM atoms in Bohr.

        epsilon_mm: torch.Tensor (N_BATCH, N_MM_ATOMS)
            Lennard-Jones epsilon of the MM atoms in Hartree.

        mask_qm: torch.Tensor (N_BATCH, N_QM_ATOMS)
            Mask of the QM atoms, True for real atoms and False for padding.

        cell: Optional[torch.Tensor] (N_BATCH, 3, 3)
            The simulation cell vectors in Bohr. Used for the volume in
            the long-range correction, which isn't added for a singular
            cell.

        Returns
        -------

        result: torch.Tensor (N_BATCH,)
            The Lennard-Jones energy in Hartree.
        """
        # QM atoms that take part in the interaction. The comparison is
        # written such that an epsilon that is not a number isn't discarded.
        valid_qm = mask_qm & ~(epsilon_qm <= 0)

        # MM atoms that take part in the interaction.
        valid_mm = ~(epsilon_mm <= 0)

        # Pairs that contribute to the energy.
        valid = valid_qm.unsqueeze(2) & valid_mm.unsqueeze(1)

        # Squared distances between the QM and the MM atoms. The Cartesian
        # components are summed over a leading dimension of contiguous
        # arrays, which is faster than a sum over the trailing dimension.
        # The other pairs are given a unit distance, so that their energy
        # is finite and has finite gradients before it is discarded.
        xyz_qm_t = xyz_qm.transpose(1, 2).contiguous()
        xyz_mm_t = xyz_mm.transpose(1, 2).contiguous()
        rr = xyz_mm_t.unsqueeze(2) - xyz_qm_t.unsqueeze(3)
        r2 = (rr * rr).sum(1)
        r2 = _torch.where(valid, r2, _torch.ones_like(r2))

        # Mask inactive epsilons before multiplication, so a non-finite
        # partner cannot leak a gradient into an excluded atom.
        epsilon_i = _torch.where(valid_qm, epsilon_qm, 1.0)
        epsilon_j = _torch.where(valid_mm, epsilon_mm, 1.0)

        # Lorentz-Berthelot combining rules.
        sigma = 0.5 * (sigma_qm.unsqueeze(2) + sigma_mm.unsqueeze(1))
        epsilon2 = epsilon_i.unsqueeze(2) * epsilon_j.unsqueeze(1)
        # Mask the whole pair before the square root and powers.
        sigma = _torch.where(valid, sigma, 1.0)
        epsilon2 = _torch.where(valid, epsilon2, 1.0)
        epsilon = _torch.sqrt(epsilon2)

        x6 = (sigma * sigma / r2) ** 3
        energy = 4.0 * epsilon * (x6 * x6 - x6)

        if self._use_cutoff:
            r = _torch.sqrt(r2)
            if self._use_switch:
                energy = energy * _switching_function(
                    r, self._cutoff, self._switch_width
                )
            else:
                energy = _torch.where(
                    r < self._cutoff, energy, _torch.zeros_like(energy)
                )

        energy = _torch.where(valid, energy, _torch.zeros_like(energy))
        E_lj = energy.sum(dim=(1, 2))

        # The parameters of the environment are only stored with a cutoff.
        if cell is not None and self._sigma_env.shape[0] > 0:
            E_lj = E_lj + self._get_long_range_correction(
                sigma_qm, epsilon_qm, valid_qm, cell
            )

        return E_lj

    def _get_long_range_correction(
        self, sigma_qm: Tensor, epsilon_qm: Tensor, valid_qm: Tensor, cell: Tensor
    ) -> Tensor:
        """
        Internal method, calculates the long-range correction, i.e. the
        energy that is removed by the cutoff and the switching function for
        a uniform density of the environment atoms:

            E = 16 pi / V * sum_i sum_t n_t * epsilon_it
                * (sigma_it^12 * I12 - sigma_it^6 * I6)

        where i runs over the QM atoms, t over the atom types of the
        environment, n_t is the number of atoms of a type, V is the volume
        of the cell, and I6 and I12 are the radial integrals returned by
        _get_tail_integrals.

        Parameters
        ----------

        sigma_qm: torch.Tensor (N_BATCH, N_QM_ATOMS)
            Lennard-Jones sigma of the QM atoms in Bohr.

        epsilon_qm: torch.Tensor (N_BATCH, N_QM_ATOMS)
            Lennard-Jones epsilon of the QM atoms in Hartree.

        valid_qm: torch.Tensor (N_BATCH, N_QM_ATOMS)
            Mask of the QM atoms that take part in the interaction.

        cell: torch.Tensor (N_BATCH, 3, 3)
            The simulation cell vectors in Bohr.

        Returns
        -------

        result: torch.Tensor (N_BATCH,)
            The long-range correction in Hartree.
        """
        valid = valid_qm.unsqueeze(2)

        # The result has the data type of the parameters of the QM atoms.
        sigma_env = self._sigma_env.to(sigma_qm.dtype)
        epsilon_env = self._epsilon_env.to(sigma_qm.dtype)
        count_env = self._count_env.to(sigma_qm.dtype)

        sigma = 0.5 * (sigma_qm.unsqueeze(2) + sigma_env)
        sigma = _torch.where(valid, sigma, _torch.ones_like(sigma))
        epsilon2 = epsilon_qm.unsqueeze(2) * epsilon_env
        epsilon2 = _torch.where(valid, epsilon2, _torch.ones_like(epsilon2))
        epsilon = _torch.sqrt(epsilon2)

        sigma6 = sigma**6
        terms = (
            count_env
            * epsilon
            * (sigma6 * sigma6 * self._integral12 - sigma6 * self._integral6)
        )
        terms = _torch.where(valid, terms, _torch.zeros_like(terms))

        # A singular cell, e.g. a near-zero cell for a system that isn't
        # periodic, is treated as non-periodic, so no correction is added.
        periodic = _is_periodic(cell)
        volume = _torch.where(periodic, _det(cell).abs(), 1.0)
        correction = (16.0 * _math.pi / volume) * terms.sum(dim=(1, 2))

        return _torch.where(periodic, correction, 0.0)

    @staticmethod
    def _get_tail_integrals(cutoff, switch_distance=None):
        """
        Internal method, calculates the radial integrals of the long-range
        correction,

            I6 = int_0^inf (1 - S(r)) r^-4 dr
            I12 = int_0^inf (1 - S(r)) r^-10 dr

        where S(r) is the switching function, or a step at the cutoff if
        there is no switching distance. Beyond the cutoff the integrals are
        analytic, 1 / (3 cutoff^3) and 1 / (9 cutoff^9); the switching region
        is integrated by Gauss-Legendre quadrature.

        Parameters
        ----------

        cutoff: float
            The cutoff distance in Bohr.

        switch_distance: float
            The distance in Bohr at which the switching function starts.

        Returns
        -------

        result: (float, float)
            The integrals I6, in Bohr^-3, and I12, in Bohr^-9.
        """
        integral6 = 1.0 / (3.0 * cutoff**3)
        integral12 = 1.0 / (9.0 * cutoff**9)

        if switch_distance is not None:
            nodes, weights = _np.polynomial.legendre.leggauss(128)
            half_width = 0.5 * (cutoff - switch_distance)
            x = 0.5 * (1.0 + nodes)
            r = switch_distance + (cutoff - switch_distance) * x
            # One minus the switching function.
            removed = x * x * x * (6.0 * x * x - 15.0 * x + 10.0)
            integral6 += half_width * _np.dot(weights, removed * r**-4)
            integral12 += half_width * _np.dot(weights, removed * r**-10)

        return float(integral6), float(integral12)
