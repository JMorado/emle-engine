# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""Electrostatic interaction between the QM region and the MM charges."""

__author__ = "Kirill Zinovjev"
__email__ = "kzinovjev@gmail.com"

__all__ = ["Electrostatics"]

import torch as _torch

from torch import Tensor
from typing import Tuple, Optional

from .._utils import _solve


class Electrostatics(_torch.nn.Module):
    """
    Static and induced electrostatic embedding energies of a batch of QM
    systems in the field of MM point charges, computed from the valence
    shell widths, core charges, valence charges and A_thole tensor of the
    QM atoms, for example as predicted by EMLEBase.
    """

    # TorchScript constants, so that the fused operator branch of forward is
    # only compiled when the operators are used, and the damping of the
    # induced field is resolved when the module is compiled.
    __constants__ = ["_use_fused_ops", "_damp_induced_field"]

    def __init__(
        self, method="electrostatic", use_fused_ops=False, damp_induced_field=True
    ):
        """
        Constructor.

        Parameters
        ----------

        method: str
            The embedding method: "electrostatic", "mechanical", "nonpol",
            or "mm". The valence charges are added to the core charges for
            "mechanical", and the induced energy is only computed for
            "electrostatic". For "mm" the caller passes the MM charges of
            the QM atoms as 'q_core' and zeros as 'q_val'; the energies are
            then computed as for "nonpol".

        use_fused_ops: bool
            Whether to use the fused C++/CUDA operators (see emle._ops).

        damp_induced_field: bool
            Whether the field of the MM charges that induces the dipoles of
            the QM atoms is damped with the Slater factor of the valence
            densities (Eq. 20 in 10.1021/acs.jctc.2c00914). If False, the
            field of the bare point charges is used, which is needed for
            models that were parametrised with an undamped field. This must
            be True when 'use_fused_ops' is True.
        """

        # Call the base class constructor.
        super().__init__()

        if not isinstance(method, str):
            raise TypeError("'method' must be of type 'str'")
        if method not in ["electrostatic", "mechanical", "nonpol", "mm"]:
            raise ValueError(
                "'method' must be 'electrostatic', 'mechanical', 'nonpol', or 'mm'"
            )
        self._method = method

        if not isinstance(use_fused_ops, bool):
            raise TypeError("'use_fused_ops' must be of type 'bool'")
        if not isinstance(damp_induced_field, bool):
            raise TypeError("'damp_induced_field' must be of type 'bool'")
        if use_fused_ops and not damp_induced_field:
            raise ValueError(
                "'damp_induced_field' must be True when 'use_fused_ops' is True"
            )
        self._damp_induced_field = damp_induced_field
        if use_fused_ops:
            from ..._ops import load_ops

            load_ops()
        self._use_fused_ops = use_fused_ops

    def forward(
        self,
        xyz_qm: Tensor,
        xyz_mm: Tensor,
        charges_mm: Tensor,
        s: Tensor,
        q_core: Tensor,
        q_val: Tensor,
        A_thole: Tensor,
        mask_qm: Tensor,
        mu: Optional[Tensor] = None,
        theta: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Compute the static and induced electrostatic energies.

        Parameters
        ----------

        xyz_qm: torch.Tensor (N_BATCH, N_QM_ATOMS, 3)
            Positions of QM atoms in Bohr.

        xyz_mm: torch.Tensor (N_BATCH, N_MM_ATOMS, 3)
            Positions of MM atoms in Bohr.

        charges_mm: torch.Tensor (N_BATCH, N_MM_ATOMS,)
            MM point charges in atomic units.

        s: torch.Tensor (N_BATCH, N_QM_ATOMS,)
            MBIS valence shell widths.

        q_core: torch.Tensor (N_BATCH, N_QM_ATOMS,)
            QM core charges.

        q_val: torch.Tensor (N_BATCH, N_QM_ATOMS,)
            QM valence charges.

        A_thole: torch.Tensor (N_BATCH, N_QM_ATOMS * 3, N_QM_ATOMS * 3)
            The A matrix for induced dipoles prediction.

        mask_qm: torch.Tensor (N_BATCH, N_QM_ATOMS)
            Mask of the QM atoms, True for real atoms and False for padding.

        mu: Optional[torch.Tensor] (N_BATCH, N_QM_ATOMS, 3)
            QM static atomic dipoles.

        theta: Optional[torch.Tensor] (N_BATCH, N_QM_ATOMS, 3, 3)
            QM static atomic quadrupoles (symmetric traceless Cartesian).

        Returns
        -------

        result: (torch.Tensor (N_BATCH,), torch.Tensor (N_BATCH,))
            The static and induced electrostatic energies in Hartree.
        """
        batch_size = xyz_qm.shape[0]

        mask = mask_qm.unsqueeze(-1)

        if self._method == "mechanical":
            q_core = q_core + q_val
            q_val = _torch.zeros_like(
                q_core, dtype=charges_mm.dtype, device=charges_mm.device
            )

        if self._use_fused_ops:
            if mu is None and theta is None:
                # Static energy, induced fields and the field of the MM charges
                # from one fused pass over the QM/MM pairs; the induced energy
                # is -0.5 mu . F0, with mu = A_thole^-1 fields.
                E_static, fields, F0 = _torch.ops.emle.electrostatics(
                    xyz_qm,
                    xyz_mm,
                    charges_mm,
                    s,
                    q_core,
                    q_val,
                    mask_qm,
                )
                if self._method == "electrostatic":
                    mu_ind = _solve(A_thole, fields.reshape(batch_size, -1))
                    E_ind = -0.5 * _torch.sum(
                        mu_ind * F0.reshape(batch_size, -1), dim=1
                    )
                else:
                    E_ind = _torch.zeros_like(E_static)
                return E_static, E_ind

        mesh_data = _get_mesh_data(xyz_qm, xyz_mm, s, mask)
        E_static = Electrostatics.get_static_energy(
            q_core, q_val, charges_mm, mesh_data, mu, theta
        )

        # Compute the induced energy.
        if self._method == "electrostatic":
            E_ind = Electrostatics.get_induced_energy(
                A_thole, charges_mm, s, mesh_data, mask, self._damp_induced_field
            )
        else:
            E_ind = _torch.zeros_like(
                E_static, dtype=charges_mm.dtype, device=charges_mm.device
            )

        return E_static, E_ind

    @staticmethod
    def get_static_energy(
        q_core: Tensor,
        q_val: Tensor,
        charges_mm: Tensor,
        mesh_data: Tuple[Tensor, Tensor, Tensor, Tensor],
        mu: Optional[Tensor] = None,
        theta: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Calculate the static electrostatic energy.

        Parameters
        ----------

        q_core: torch.Tensor (N_BATCH, N_QM_ATOMS,)
            QM core charges.

        q_val: torch.Tensor (N_BATCH, N_QM_ATOMS,)
            QM valence charges.

        charges_mm: torch.Tensor (N_BATCH, N_MM_ATOMS,)
            MM charges.

        mesh_data: mesh_data object (output of _get_mesh_data)
            Mesh data object.

        mu: Optional[torch.Tensor] (N_BATCH, N_QM_ATOMS, 3)
            QM static atomic dipoles.

        theta: Optional[torch.Tensor] (N_BATCH, N_QM_ATOMS, 3, 3)
            QM static atomic quadrupoles (symmetric traceless Cartesian).

        Returns
        -------

        result: torch.Tensor (N_BATCH,)
            Static electrostatic energy.
        """
        return _static_energy(q_core, q_val, charges_mm, mesh_data, mu, theta)

    @staticmethod
    def get_induced_energy(
        A_thole: Tensor,
        charges_mm: Tensor,
        s: Tensor,
        mesh_data: Tuple[Tensor, Tensor, Tensor, Tensor],
        mask: Tensor,
        damp_induced_field: bool = True,
    ) -> Tensor:
        """
        Calculate the induced electrostatic energy.

        Parameters
        ----------

        A_thole: torch.Tensor (N_BATCH, MAX_QM_ATOMS * 3, MAX_QM_ATOMS * 3)
            The A matrix for induced dipoles prediction.

        charges_mm: torch.Tensor (N_BATCH, MAX_MM_ATOMS,)
            MM charges.

        s: torch.Tensor (N_BATCH, MAX_QM_ATOMS,)
            MBIS valence shell widths.

        mesh_data: mesh_data object (output of _get_mesh_data)
            Mesh data object.

        mask: torch.Tensor (N_BATCH, MAX_QM_ATOMS)
            Mask for padded coordinates.

        damp_induced_field: bool
            Whether the field of the MM charges that induces the dipoles is
            damped with the Slater factor.

        Returns
        -------

        result: torch.Tensor (N_BATCH,)
            Induced electrostatic energy.
        """
        return _induced_energy(
            A_thole, charges_mm, s, mesh_data, mask, damp_induced_field
        )


# The functions below are not static methods of Electrostatics, since they are
# also needed outside of the class, e.g. by the wrappers of EMLEBase, and
# TorchScript code can only call a static method through the class once a
# module of that class has been compiled.


def _static_energy(
    q_core: Tensor,
    q_val: Tensor,
    charges_mm: Tensor,
    mesh_data: Tuple[Tensor, Tensor, Tensor, Tensor],
    mu: Optional[Tensor] = None,
    theta: Optional[Tensor] = None,
) -> Tensor:
    """See Electrostatics.get_static_energy."""
    vpot_q_core = _get_vpot_q(q_core, mesh_data[0])
    vpot_q_val = _get_vpot_q(q_val, mesh_data[1])
    vpot_static = vpot_q_core + vpot_q_val
    if mu is not None:
        vpot_mu = _get_vpot_mu(mu, mesh_data[2])
        vpot_static = vpot_static + vpot_mu
    if theta is not None:
        vpot_theta = _get_vpot_theta(theta, mesh_data[0], mesh_data[2], mesh_data[3])
        vpot_static = vpot_static + vpot_theta
    return _torch.sum(vpot_static * charges_mm, dim=1)


def _induced_energy(
    A_thole: Tensor,
    charges_mm: Tensor,
    s: Tensor,
    mesh_data: Tuple[Tensor, Tensor, Tensor, Tensor],
    mask: Tensor,
    damp_induced_field: bool = True,
) -> Tensor:
    """See Electrostatics.get_induced_energy."""
    mu_ind = _get_mu_ind(A_thole, mesh_data, charges_mm, s, mask, damp_induced_field)
    vpot_ind = _get_vpot_mu(mu_ind, mesh_data[2])
    return _torch.sum(vpot_ind * charges_mm, dim=1) * 0.5


def _get_mu_ind(
    A: Tensor,
    mesh_data: Tuple[Tensor, Tensor, Tensor, Tensor],
    q: Tensor,
    s: Tensor,
    mask: Tensor,
    damp_induced_field: bool = True,
) -> Tensor:
    """
    Internal method, calculates induced atomic dipoles
    (Eq. 20 in 10.1021/acs.jctc.2c00914)

    Parameters
    ----------

    A: torch.Tensor (N_BATCH, MAX_QM_ATOMS * 3, MAX_QM_ATOMS * 3)
        The A matrix for induced dipoles prediction.

    mesh_data: mesh_data object (output of _get_mesh_data)

    q: torch.Tensor (N_BATCH, MAX_MM_ATOMS,)
        MM point charges.

    s: torch.Tensor (N_BATCH, N_QM_ATOMS,)
        MBIS valence shell widths.

    q_val: torch.Tensor (N_BATCH, N_QM_ATOMS,)
        MBIS valence charges.

    mask: torch.Tensor (N_BATCH, N_QM_ATOMS)
        Mask for padded coordinates.

    damp_induced_field: bool
        Whether the field of the MM charges is damped with the Slater
        factor.

    Returns
    -------

    result: torch.Tensor (N_BATCH, MAX_QM_ATOMS, 3)
        Array of induced dipoles
    """
    if damp_induced_field:
        # Padding atoms get unit distances and widths to keep gradients finite.
        r = _torch.where(mask, mesh_data[3], 1.0)
        s = _torch.where(mask, s.unsqueeze(2), 1.0)
        f1 = _torch.where(mask, _get_f1_slater(r, s * 2.0), 0.0)
    else:
        f1 = mask.to(mesh_data[0].dtype).expand_as(mesh_data[0])
    # Combine the scalar weights first, so the (N_BATCH, N_QM_ATOMS,
    # N_MM_ATOMS, 3) T1 tensor is only multiplied once.
    w = f1 * q.unsqueeze(1)
    fields = _torch.sum(mesh_data[2] * w.unsqueeze(-1), dim=2).reshape(len(s), -1)

    mu_ind = _solve(A, fields)
    return mu_ind.reshape((mu_ind.shape[0], -1, 3))


def _get_vpot_q(q, T0):
    """
    Internal method to calculate the electrostatic potential.

    Parameters
    ----------

    q: torch.Tensor (N_BATCH, MAX_QM_ATOMS,)
        QM charges (q_core or q_val).

    T0: torch.Tensor (N_BATCH, MAX_QM_ATOMS, MAX_MM_ATOMS)
        T0 tensor for QM atoms over MM atom positions.

    Returns
    -------

    result: torch.Tensor (N_BATCH, MAX_MM_ATOMS)
        Electrostatic potential over MM atoms.
    """
    return _torch.sum(T0 * q.unsqueeze(2), dim=1)


def _get_vpot_mu(mu: Tensor, T1: Tensor) -> Tensor:
    """
    Internal method to calculate the electrostatic potential generated
    by atomic dipoles.

    Parameters
    ----------

    mu: torch.Tensor (N_BATCH, MAX_QM_ATOMS, 3)
        Atomic dipoles.

    T1: torch.Tensor (N_BATCH, MAX_QM_ATOMS, MAX_MM_ATOMS, 3)
        T1 tensor for QM atoms over MM atom positions.

    Returns
    -------

    result: torch.Tensor (N_BATCH, MAX_MM_ATOMS)
        Electrostatic potential over MM atoms.
    """
    return -_torch.sum(T1 * mu.unsqueeze(2), dim=(1, 3))


def _get_vpot_theta(theta: Tensor, r_inv: Tensor, T1: Tensor, r: Tensor) -> Tensor:
    """
    Internal method to calculate the electrostatic potential generated
    by atomic quadrupoles.

    The potential at an MM site from a Cartesian quadrupole theta at
    displacement rr is theta_ab (3 rr_a rr_b - r^2 delta_ab) / (2 r^5).
    Since T1 = -rr / r^3, rr_a rr_b / r^5 = r T1_a T1_b.

    Parameters
    ----------

    theta: torch.Tensor (N_BATCH, MAX_QM_ATOMS, 3, 3)
        Atomic quadrupoles (symmetric, traceless).

    r_inv: torch.Tensor (N_BATCH, MAX_QM_ATOMS, MAX_MM_ATOMS)
        Inverse distances, zero for excluded pairs.

    T1: torch.Tensor (N_BATCH, MAX_QM_ATOMS, MAX_MM_ATOMS, 3)
        T1 tensor, zero for excluded pairs.

    r: torch.Tensor (N_BATCH, MAX_QM_ATOMS, MAX_MM_ATOMS)
        Distances.

    Returns
    -------

    result: torch.Tensor (N_BATCH, MAX_MM_ATOMS)
        Electrostatic potential over MM atoms.
    """
    return 1.5 * _torch.einsum(
        "ijab,ijka,ijkb,ijk->ik", theta, T1, T1, r
    ) - 0.5 * _torch.einsum("ijaa,ijk->ik", theta, r_inv**3)


def _get_mesh_data(
    xyz: Tensor,
    xyz_mesh: Tensor,
    s: Tensor,
    mask: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Internal method, calculates mesh_data object.

    Parameters
    ----------

    xyz: torch.Tensor (N_BATCH, MAX_QM_ATOMS, 3)
        Atomic positions.

    xyz_mesh: torch.Tensor (N_BATCH, MAX_MM_ATOMS, 3)
        MM positions.

    s: torch.Tensor (N_BATCH, MAX_QM_ATOMS,)
        MBIS valence widths.

    mask: torch.Tensor (N_BATCH, MAX_QM_ATOMS)
        Mask for padded coordinates.

    Returns
    -------

    result: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        The inverse distances, the Slater T0 tensor, the T1 tensor and the
        distances. Pairs at zero distance are excluded.
    """
    rr = xyz_mesh.unsqueeze(1) - xyz.unsqueeze(2)
    r2 = (rr * rr).sum(-1)

    # Exclude padded QM atoms, and MM atoms on top of a QM atom, using unit
    # distances for them so that the gradients stay finite.
    pair = mask & (r2 > 0.0)
    r = _torch.where(pair, r2, 1.0).sqrt()
    r_inv = _torch.where(pair, 1.0 / (r + 1e-10), 0.0)
    s = _torch.where(mask, s.unsqueeze(2), 1.0)
    T0_slater = _torch.where(pair, _get_T0_slater(r, s), 0.0)
    T1 = rr * (-(r_inv**3)).unsqueeze(-1)

    return r_inv, T0_slater, T1, r


def _get_f1_slater(r: Tensor, s: Tensor) -> Tensor:
    """
    Internal method, calculates damping factors for Slater densities.

    Parameters
    ----------

    r: torch.Tensor (N_BATCH, MAX_QM_ATOMS, MAX_MM_ATOMS)
        Distances from QM to MM atoms.

    s: torch.Tensor (N_BATCH, MAX_QM_ATOMS,)
        MBIS valence widths.

    Returns
    -------

    result: torch.Tensor (N_BATCH, MAX_QM_ATOMS, MAX_MM_ATOMS)
    """
    # Closed form of T0_slater(r, s) * r - exp(-r / s) / s * (0.5 + r / (2 * s)) * r
    x = r / s
    return 1 - (1 + x * (1 + 0.5 * x)) * _torch.exp(-x)


def _get_T0_slater(r: Tensor, s: Tensor) -> Tensor:
    """
    Internal method, calculates T0 tensor for Slater densities.

    Parameters
    ----------

    r: torch.Tensor (N_BATCH, MAX_QM_ATOMS, MAX_MM_ATOMS)
        Distances from QM to MM atoms.

    s: torch.Tensor (N_BATCH, MAX_QM_ATOMS,)
        MBIS valence widths.

    Returns
    -------

    results: torch.Tensor (N_BATCH, MAX_QM_ATOMS, MAX_MM_ATOMS)
    """
    return (1 - (1 + r / (s * 2)) * _torch.exp(-r / s)) / r
