# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""EMLE base model implementation."""

__author__ = "Kirill Zinovjev"
__email__ = "kzinovjev@gmail.com"

__all__ = ["EMLEBase"]

import numpy as _np

import torch as _torch

from torch import Tensor
from typing import Tuple, Optional

import torchani as _torchani

from ._utils import _sanitize_alpha_mode


class EMLEBase(_torch.nn.Module):
    """
    Base class for the EMLE model. This is used to compute valence shell
    widths, core charges, valence charges, and the A_thole tensor for a batch
    of QM systems, which in turn can be used to compute static and induced
    electrostatic embedding energies using the EMLE model.
    """

    # Store the list of supported species.
    _species = [1, 6, 7, 8, 16]

    def __init__(
        self,
        params,
        n_ref,
        ref_features,
        q_core,
        emle_aev_computer=None,
        species=None,
        alpha_mode="fixed",
        device=None,
        dtype=None,
    ):
        """
        Constructor.

        Parameters
        ----------

        params: dict
            EMLE model parameters. The optional entries 'c6_Z' and
            'ref_values_c6' add the prediction of the dispersion parameters
            returned by 'get_dispersion_parameters'. A further optional entry,
            'ref_values_sigma_scale', holds the reference values of the atomic
            radius scaling factors, which are one when it is absent.

        n_ref: torch.Tensor
            number of GPR references for each element in species list

        ref_features: torch.Tensor
            Feature vectors for GPR references.

        q_core: torch.Tensor
            Core charges for each element in species list.

        alpha_mode: str
            How atomic polarizabilities are calculated.
                "fixed":
                    one volume scaling factor is used for each species
                "flexible":
                    scaling factors are obtained with GPR using the values learned
                    for each reference environment

        emle_aev_computer: EMLEAEVComputer
            EMLE AEV computer instance used to compute AEVs (masked and normalized).

        species: List[int], Tuple[int], numpy.ndarray, torch.Tensor
            List of species (atomic numbers) supported by the EMLE model.

        device: torch.device
            The device on which to run the model.

        dtype: torch.dtype
            The data type to use for the models floating point tensors.
        """

        # Call the base class constructor.
        super().__init__()

        # Validate the parameters.
        if not isinstance(params, dict):
            raise TypeError("'params' must be of type 'dict'")
        if not all(
            k in params
            for k in ["a_QEq", "a_Thole", "ref_values_s", "ref_values_chi", "k_Z"]
        ):
            raise ValueError(
                "'params' must contain keys 'a_QEq', 'a_Thole', 'ref_values_s', 'ref_values_chi', and 'k_Z'"
            )

        # Validate the number of references.
        if not isinstance(n_ref, _torch.Tensor):
            raise TypeError("'n_ref' must be of type 'torch.Tensor'")
        if len(n_ref.shape) != 1:
            raise ValueError("'n_ref' must be a 1D tensor")
        if not n_ref.dtype == _torch.int64:
            raise ValueError("'n_ref' must have dtype 'torch.int64'")

        # Validate the reference features.
        if not isinstance(ref_features, _torch.Tensor):
            raise TypeError("'ref_features' must be of type 'torch.Tensor'")
        if len(ref_features.shape) != 3:
            raise ValueError("'ref_features' must be a 3D tensor")
        if not ref_features.dtype in (_torch.float64, _torch.float32):
            raise ValueError(
                "'ref_features' must have dtype 'torch.float64' or 'torch.float32'"
            )

        # Validate the core charges.
        if not isinstance(q_core, _torch.Tensor):
            raise TypeError("'q_core' must be of type 'torch.Tensor'")
        if len(q_core.shape) != 1:
            raise ValueError("'q_core' must be a 1D tensor")
        if not q_core.dtype in (_torch.float64, _torch.float32):
            raise ValueError(
                "'q_core' must have dtype 'torch.float64' or 'torch.float32'"
            )

        # Validate the alpha mode.
        self._alpha_mode = _sanitize_alpha_mode(alpha_mode)

        # Validate the AEV computer.
        if emle_aev_computer is not None:
            from ._emle_aev_computer import EMLEAEVComputer

            allowed_types = [EMLEAEVComputer, _torchani.AEVComputer]
            if not isinstance(emle_aev_computer, tuple(allowed_types)):
                raise TypeError("'aev_computer' must be of type 'torchani.AEVComputer'")
        self._emle_aev_computer = emle_aev_computer

        if device is not None:
            if not isinstance(device, _torch.device):
                raise TypeError("'device' must be of type 'torch.device'")
        else:
            device = _torch.get_default_device()

        if dtype is not None:
            if not isinstance(dtype, _torch.dtype):
                raise TypeError("'dtype' must be of type 'torch.dtype'")
        else:
            dtype = _torch.get_default_dtype()
        self._dtype = dtype

        # Store model parameters as tensors.
        self.a_QEq = _torch.nn.Parameter(params["a_QEq"])
        self.a_Thole = _torch.nn.Parameter(params["a_Thole"])
        self.ref_values_s = _torch.nn.Parameter(params["ref_values_s"])
        self.ref_values_chi = _torch.nn.Parameter(params["ref_values_chi"])
        self.k_Z = _torch.nn.Parameter(params["k_Z"])

        if self._alpha_mode == "flexible":
            try:
                self.ref_values_sqrtk = _torch.nn.Parameter(params["sqrtk_ref"])
            except:
                msg = (
                    "Missing 'sqrtk_ref' key in params. This is required when "
                    "using 'flexible' alpha mode."
                )
                raise ValueError(msg)

        # Validate the species.
        if species is None:
            # Use the default species.
            species = self._species
        if isinstance(species, (_np.ndarray, _torch.Tensor)):
            species = species.tolist()
        if not isinstance(species, (tuple, list)):
            raise TypeError(
                "'species' must be of type 'list', 'tuple', or 'numpy.ndarray'"
            )
        if not all(isinstance(s, int) for s in species):
            raise TypeError("All elements of 'species' must be of type 'int'")
        if not all(s > 0 for s in species):
            raise ValueError("All elements of 'species' must be greater than zero")
        self._species = species

        # Create a map between species and their indices in the model.
        species_map = _np.full(max(species) + 2, fill_value=-1, dtype=_np.int64)
        for i, s in enumerate(species):
            species_map[s] = i
        species_map = _torch.tensor(species_map, dtype=_torch.int64, device=device)

        # Zero values that would be subnormal in float32, since arithmetic on
        # them is very slow on x86 CPUs.
        tiny = _torch.finfo(_torch.float32).tiny
        ref_features = ref_features.masked_fill(ref_features.abs() < tiny, 0.0)

        # Compute the inverse of the K matrix.
        Kinv = self._get_Kinv(ref_features, 1e-3)

        # Calculate GPR coefficients for the valence shell widths (s)
        # and electronegativities (chi).
        ref_mean_s, c_s = self._get_c(n_ref, self.ref_values_s, Kinv)
        ref_mean_chi, c_chi = self._get_c(n_ref, self.ref_values_chi, Kinv)

        if self._alpha_mode == "fixed":
            ref_mean_sqrtk = _torch.zeros_like(ref_mean_s, dtype=dtype, device=device)
            c_sqrtk = _torch.zeros_like(c_s, dtype=dtype, device=device)
        else:
            ref_mean_sqrtk, c_sqrtk = self._get_c(n_ref, self.ref_values_sqrtk, Kinv)

        # Boolean mask for valid GPR references: shape (n_species, max_n_ref).
        # Stored as a float buffer so it can be multiplied directly with the
        # coefficient tensors inside _gpr without a dtype cast.  Using the mask
        # at call time (rather than pre-multiplying it into the coefficients)
        # means the training code can update _c_chi / _c_sqrtk freely without
        # creating stale derived buffers.
        max_n_ref = ref_features.shape[1]
        ref_mask = (
            _torch.arange(max_n_ref, device=device).unsqueeze(0) < n_ref.unsqueeze(1)
        ).to(dtype)

        # Store the current device.
        self._device = device

        # Register constants as buffers.
        self.register_buffer("_species_map", species_map)
        self.register_buffer("_Kinv", Kinv)
        self.register_buffer("_q_core", q_core)
        self.register_buffer("_ref_features", ref_features)
        self.register_buffer("_n_ref", n_ref)
        self.register_buffer("_ref_mean_s", ref_mean_s)
        self.register_buffer("_ref_mean_chi", ref_mean_chi)
        self.register_buffer("_ref_mean_sqrtk", ref_mean_sqrtk)
        self.register_buffer("_c_s", c_s)
        self.register_buffer("_c_chi", c_chi)
        self.register_buffer("_c_sqrtk", c_sqrtk)
        self.register_buffer("_ref_mask", ref_mask)

        # Validate the optional parameters of the dispersion model.
        c6_Z = params.get("c6_Z")
        ref_values_c6 = params.get("ref_values_c6")
        ref_values_sigma_scale = params.get("ref_values_sigma_scale")
        if (c6_Z is None) != (ref_values_c6 is None):
            raise ValueError(
                "'params' must contain both 'c6_Z' and 'ref_values_c6', or neither"
            )
        if c6_Z is None and ref_values_sigma_scale is not None:
            raise ValueError(
                "'ref_values_sigma_scale' requires 'c6_Z' and 'ref_values_c6' "
                "in 'params'"
            )

        if c6_Z is not None:
            # Without reference values the radius scaling factors are one.
            if ref_values_sigma_scale is None:
                ref_values_sigma_scale = _torch.ones_like(ref_values_c6)

            self.c6_Z = _torch.nn.Parameter(c6_Z)
            self.ref_values_c6 = _torch.nn.Parameter(ref_values_c6)
            self.ref_values_sigma_scale = _torch.nn.Parameter(ref_values_sigma_scale)

            # Calculate GPR coefficients for the XDM moments (c6) and the
            # atomic radius scaling factors (sigma_scale).
            ref_mean_c6, c_c6 = self._get_c(n_ref, self.ref_values_c6, Kinv)
            ref_mean_sigma_scale, c_sigma_scale = self._get_c(
                n_ref, self.ref_values_sigma_scale, Kinv
            )
        else:
            # Models without dispersion parameters keep the same parameters
            # and buffers as before.
            self.register_parameter("c6_Z", None)
            self.register_parameter("ref_values_c6", None)
            self.register_parameter("ref_values_sigma_scale", None)
            ref_mean_c6 = None
            c_c6 = None
            ref_mean_sigma_scale = None
            c_sigma_scale = None

        self.register_buffer("_ref_mean_c6", ref_mean_c6)
        self.register_buffer("_c_c6", c_c6)
        self.register_buffer("_ref_mean_sigma_scale", ref_mean_sigma_scale)
        self.register_buffer("_c_sigma_scale", c_sigma_scale)

    def to(self, *args, **kwargs):
        """
        Performs Tensor dtype and/or device conversion on the model.
        """
        self._emle_aev_computer = self._emle_aev_computer.to(*args, **kwargs)
        self._species_map = self._species_map.to(*args, **kwargs)
        self._Kinv = self._Kinv.to(*args, **kwargs)
        self._q_core = self._q_core.to(*args, **kwargs)
        self._ref_features = self._ref_features.to(*args, **kwargs)
        self._n_ref = self._n_ref.to(*args, **kwargs)
        self._ref_mean_s = self._ref_mean_s.to(*args, **kwargs)
        self._ref_mean_chi = self._ref_mean_chi.to(*args, **kwargs)
        self._ref_mean_sqrtk = self._ref_mean_sqrtk.to(*args, **kwargs)
        self._c_s = self._c_s.to(*args, **kwargs)
        self._c_chi = self._c_chi.to(*args, **kwargs)
        self._c_sqrtk = self._c_sqrtk.to(*args, **kwargs)
        self._ref_mask = self._ref_mask.to(*args, **kwargs)
        self.k_Z = _torch.nn.Parameter(self.k_Z.to(*args, **kwargs))
        if self.c6_Z is not None:
            self.c6_Z = _torch.nn.Parameter(self.c6_Z.to(*args, **kwargs))
            self._ref_mean_c6 = self._ref_mean_c6.to(*args, **kwargs)
            self._c_c6 = self._c_c6.to(*args, **kwargs)
            self._ref_mean_sigma_scale = self._ref_mean_sigma_scale.to(*args, **kwargs)
            self._c_sigma_scale = self._c_sigma_scale.to(*args, **kwargs)

        # Check for a device type in args and update the device attribute.
        for arg in args:
            if isinstance(arg, _torch.device):
                self._device = arg
                break

        return self

    def cuda(self, **kwargs):
        """
        Move all model parameters and buffers to CUDA memory.
        """
        self._emle_aev_computer = self._emle_aev_computer.cuda(**kwargs)
        self._species_map = self._species_map.cuda(**kwargs)
        self._Kinv = self._Kinv.cuda(**kwargs)
        self._q_core = self._q_core.cuda(**kwargs)
        self._ref_features = self._ref_features.cuda(**kwargs)
        self._n_ref = self._n_ref.cuda(**kwargs)
        self._ref_mean_s = self._ref_mean_s.cuda(**kwargs)
        self._ref_mean_chi = self._ref_mean_chi.cuda(**kwargs)
        self._ref_mean_sqrtk = self._ref_mean_sqrtk.cuda(**kwargs)
        self._c_s = self._c_s.cuda(**kwargs)
        self._c_chi = self._c_chi.cuda(**kwargs)
        self._c_sqrtk = self._c_sqrtk.cuda(**kwargs)
        self._ref_mask = self._ref_mask.cuda(**kwargs)
        self.k_Z = _torch.nn.Parameter(self.k_Z.cuda(**kwargs))
        if self.c6_Z is not None:
            self.c6_Z = _torch.nn.Parameter(self.c6_Z.cuda(**kwargs))
            self._ref_mean_c6 = self._ref_mean_c6.cuda(**kwargs)
            self._c_c6 = self._c_c6.cuda(**kwargs)
            self._ref_mean_sigma_scale = self._ref_mean_sigma_scale.cuda(**kwargs)
            self._c_sigma_scale = self._c_sigma_scale.cuda(**kwargs)

        # Update the device attribute.
        self._device = self._species_map.device

        return self

    def cpu(self, **kwargs):
        """
        Move all model parameters and buffers to CPU memory.
        """
        self._emle_aev_computer = self._emle_aev_computer.cpu(**kwargs)
        self._species_map = self._species_map.cpu(**kwargs)
        self._Kinv = self._Kinv.cpu(**kwargs)
        self._q_core = self._q_core.cpu(**kwargs)
        self._ref_features = self._ref_features.cpu(**kwargs)
        self._n_ref = self._n_ref.cpu(**kwargs)
        self._ref_mean_s = self._ref_mean_s.cpu(**kwargs)
        self._ref_mean_chi = self._ref_mean_chi.cpu(**kwargs)
        self._ref_mean_sqrtk = self._ref_mean_sqrtk.cpu(**kwargs)
        self._c_s = self._c_s.cpu(**kwargs)
        self._c_chi = self._c_chi.cpu(**kwargs)
        self._c_sqrtk = self._c_sqrtk.cpu(**kwargs)
        self._ref_mask = self._ref_mask.cpu(**kwargs)
        self.k_Z = _torch.nn.Parameter(self.k_Z.cpu(**kwargs))
        if self.c6_Z is not None:
            self.c6_Z = _torch.nn.Parameter(self.c6_Z.cpu(**kwargs))
            self._ref_mean_c6 = self._ref_mean_c6.cpu(**kwargs)
            self._c_c6 = self._c_c6.cpu(**kwargs)
            self._ref_mean_sigma_scale = self._ref_mean_sigma_scale.cpu(**kwargs)
            self._c_sigma_scale = self._c_sigma_scale.cpu(**kwargs)

        # Update the device attribute.
        self._device = self._species_map.device

        return self

    def double(self):
        """
        Casts all floating point model parameters and buffers to float64 precision.
        """
        self._emle_aev_computer = self._emle_aev_computer.double()
        self._Kinv = self._Kinv.double()
        self._q_core = self._q_core.double()
        self._ref_features = self._ref_features.double()
        self._ref_mean_s = self._ref_mean_s.double()
        self._ref_mean_chi = self._ref_mean_chi.double()
        self._ref_mean_sqrtk = self._ref_mean_sqrtk.double()
        self._c_s = self._c_s.double()
        self._c_chi = self._c_chi.double()
        self._c_sqrtk = self._c_sqrtk.double()
        self._ref_mask = self._ref_mask.double()
        self.k_Z = _torch.nn.Parameter(self.k_Z.double())
        if self.c6_Z is not None:
            self.c6_Z = _torch.nn.Parameter(self.c6_Z.double())
            self._ref_mean_c6 = self._ref_mean_c6.double()
            self._c_c6 = self._c_c6.double()
            self._ref_mean_sigma_scale = self._ref_mean_sigma_scale.double()
            self._c_sigma_scale = self._c_sigma_scale.double()
        return self

    def float(self):
        """
        Casts all floating point model parameters and buffers to float32 precision.
        """
        self._emle_aev_computer = self._emle_aev_computer.float()
        self._Kinv = self._Kinv.float()
        self._q_core = self._q_core.float()
        self._ref_features = self._ref_features.float()
        self._ref_mean_s = self._ref_mean_s.float()
        self._ref_mean_chi = self._ref_mean_chi.float()
        self._ref_mean_sqrtk = self._ref_mean_sqrtk.float()
        self._c_s = self._c_s.float()
        self._c_chi = self._c_chi.float()
        self._c_sqrtk = self._c_sqrtk.float()
        self._ref_mask = self._ref_mask.float()
        self.k_Z = _torch.nn.Parameter(self.k_Z.float())
        if self.c6_Z is not None:
            self.c6_Z = _torch.nn.Parameter(self.c6_Z.float())
            self._ref_mean_c6 = self._ref_mean_c6.float()
            self._c_c6 = self._c_c6.float()
            self._ref_mean_sigma_scale = self._ref_mean_sigma_scale.float()
            self._c_sigma_scale = self._c_sigma_scale.float()
        return self

    def forward(self, atomic_numbers, xyz_qm, q_total):
        """
        Compute the valence widths, core charges, valence charges, and
        A_thole tensor for a batch of QM systems.

        Parameters
        ----------

        atomic_numbers: torch.Tensor (N_BATCH, N_QM_ATOMS,)
            Atomic numbers of QM atoms.

        xyz_qm: torch.Tensor (N_BATCH, N_QM_ATOMS, 3)
            Positions of QM atoms in Angstrom.

        q_total: torch.Tensor (N_BATCH,)
            Total charge.

        Returns
        -------

        result: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            Valence widths, core charges and valence charges, with shape
            (N_BATCH, N_QM_ATOMS), and the A_thole tensor, with shape
            (N_BATCH, N_QM_ATOMS * 3, N_QM_ATOMS * 3).
        """
        s, q_core, q_val, A_thole, _, _ = self._forward(
            atomic_numbers, xyz_qm, q_total, False
        )
        return s, q_core, q_val, A_thole

    def _forward(
        self, atomic_numbers, xyz_qm, q_total, calc_dispersion: bool
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
        """
        Internal method that computes the outputs of the forward method and,
        optionally, the dispersion parameters, with a single GPR kernel
        evaluation.

        Parameters
        ----------

        atomic_numbers: torch.Tensor (N_BATCH, N_QM_ATOMS,)
            Atomic numbers of QM atoms.

        xyz_qm: torch.Tensor (N_BATCH, N_QM_ATOMS, 3)
            Positions of QM atoms in Angstrom.

        q_total: torch.Tensor (N_BATCH,)
            Total charge.

        calc_dispersion: bool
            Whether to compute the dispersion parameters. This requires a
            model with 'c6_Z' and 'ref_values_c6' parameters.

        Returns
        -------

        result: (torch.Tensor (N_BATCH, N_QM_ATOMS,),
                 torch.Tensor (N_BATCH, N_QM_ATOMS,),
                 torch.Tensor (N_BATCH, N_QM_ATOMS,),
                 torch.Tensor (N_BATCH, N_QM_ATOMS * 3, N_QM_ATOMS * 3,),
                 Optional[torch.Tensor] (N_BATCH, N_QM_ATOMS,),
                 Optional[torch.Tensor] (N_BATCH, N_QM_ATOMS,))
            Valence widths, core charges, valence charges, A_thole tensor,
            XDM moments, and atomic radius scaling factors. The last two
            are None unless 'calc_dispersion' is True. See
            'get_dispersion_parameters' for their definition.
        """

        # Mask for padded coordinates.
        mask = atomic_numbers > 0

        # Convert the atomic numbers to species IDs.
        species_id = self._species_map[atomic_numbers]

        # Compute the AEVs.
        aev = self._emle_aev_computer(species_id, xyz_qm)

        # Predict the MBIS valence shell widths, the electronegativities and,
        # for flexible alpha mode, the polarizability scaling factors with a
        # single GPR kernel evaluation.
        if self._alpha_mode == "flexible":
            ref_mean = _torch.stack(
                [self._ref_mean_s, self._ref_mean_chi, self._ref_mean_sqrtk]
            )
            c = _torch.stack([self._c_s, self._c_chi, self._c_sqrtk])
        else:
            ref_mean = _torch.stack([self._ref_mean_s, self._ref_mean_chi])
            c = _torch.stack([self._c_s, self._c_chi])

        # Append the XDM moments and the radius scaling factors on request.
        n_props = ref_mean.shape[0]
        if calc_dispersion:
            _, ref_mean_disp, c_disp = self._get_dispersion_gpr()
            ref_mean = _torch.cat([ref_mean, ref_mean_disp])
            c = _torch.cat([c, c_disp])

        gpr = self._gpr(aev, ref_mean, c, species_id)
        s = gpr[0]
        chi = gpr[1]

        # Convert coordinates to Bohr.
        ANGSTROM_TO_BOHR = 1.8897261258369282
        xyz_qm_bohr = xyz_qm * ANGSTROM_TO_BOHR

        r_data = self._get_r_data(xyz_qm_bohr, mask)

        q_core = self._q_core[species_id] * mask
        q = self._get_q(r_data, s, chi, q_total, mask)
        q_val = q - q_core

        k = self.k_Z[species_id]

        if self._alpha_mode == "flexible":
            k_scale = gpr[2] ** 2
            k = k_scale * k

        A_thole = self._get_A_thole(r_data, s, q_val, k, self.a_Thole)

        c6: Optional[Tensor] = None
        sigma_scale: Optional[Tensor] = None
        if calc_dispersion:
            # Read 'c6_Z' here rather than keeping the value returned above.
            # Carrying it in an optional local between the two conditional
            # blocks triggers an internal TorchScript error once this method
            # is inlined into a larger scripted model.
            c6_Z = self.c6_Z
            if c6_Z is not None:
                # Padded atoms are set to zero with a selection rather than
                # a product, so that a non-finite gradient of a later
                # operation on these zeros is discarded.
                zeros = _torch.zeros_like(gpr[n_props])
                c6 = _torch.where(mask, c6_Z[species_id] * gpr[n_props] ** 2, zeros)
                sigma_scale = _torch.where(mask, gpr[n_props + 1], zeros)

        return s, q_core, q_val, A_thole, c6, sigma_scale

    def _get_dispersion_gpr(self) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Internal method that returns 'c6_Z' and stacks the GPR coefficients
        of the XDM moments and of the atomic radius scaling factors.

        Returns
        -------

        result: (torch.Tensor (N_Z,),
                 torch.Tensor (2, N_Z),
                 torch.Tensor (2, N_Z, MAX_N_REF))
            'c6_Z', the stacked reference means and GPR coefficients.
        """
        c6_Z = self.c6_Z
        ref_mean_c6 = self._ref_mean_c6
        c_c6 = self._c_c6
        ref_mean_sigma_scale = self._ref_mean_sigma_scale
        c_sigma_scale = self._c_sigma_scale
        if (
            c6_Z is None
            or ref_mean_c6 is None
            or c_c6 is None
            or ref_mean_sigma_scale is None
            or c_sigma_scale is None
        ):
            raise ValueError(
                "The model has no dispersion parameters ('c6_Z', 'ref_values_c6')"
            )
        return (
            c6_Z,
            _torch.stack([ref_mean_c6, ref_mean_sigma_scale]),
            _torch.stack([c_c6, c_sigma_scale]),
        )

    @_torch.jit.export
    def get_dispersion_parameters(
        self, atomic_numbers: Tensor, xyz_qm: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        Predict the dispersion parameters for a batch of QM systems. This
        requires a model with 'c6_Z' and 'ref_values_c6' parameters.

        The quantity called c6 is the XDM exchange-hole dipole moment <M1^2>
        of each atom in atomic units. The atomic dispersion coefficient
        follows from it and the isotropic atomic polarizability alpha as
        C6 = 0.5 * c6 * alpha.

        Parameters
        ----------

        atomic_numbers: torch.Tensor (N_BATCH, N_QM_ATOMS,)
            Atomic numbers of QM atoms.

        xyz_qm: torch.Tensor (N_BATCH, N_QM_ATOMS, 3)
            Positions of QM atoms in Angstrom.

        Returns
        -------

        result: (torch.Tensor (N_BATCH, N_QM_ATOMS,),
                 torch.Tensor (N_BATCH, N_QM_ATOMS,))
            XDM moments in atomic units and (dimensionless) atomic radius
            scaling factors. Both are zero for padded atoms.
        """
        c6_Z, ref_mean, c = self._get_dispersion_gpr()

        # Mask for padded coordinates.
        mask = atomic_numbers > 0

        # Convert the atomic numbers to species IDs.
        species_id = self._species_map[atomic_numbers]

        # Compute the AEVs.
        aev = self._emle_aev_computer(species_id, xyz_qm)

        gpr = self._gpr(aev, ref_mean, c, species_id)
        # Padded atoms are set to zero with a selection rather than a product,
        # so that a non-finite gradient of a later operation on these zeros
        # is discarded.
        zeros = _torch.zeros_like(gpr[0])
        c6 = _torch.where(mask, c6_Z[species_id] * gpr[0] ** 2, zeros)
        sigma_scale = _torch.where(mask, gpr[1], zeros)

        return c6, sigma_scale

    @classmethod
    def _get_Kinv(cls, ref_features, sigma):
        """
        Internal function to compute the inverse of the K matrix for GPR.

        Parameters
        ----------

        ref_features: torch.Tensor (N_Z, MAX_N_REF, N_FEAT)
            The basis feature vectors for each species.

        sigma: float
            The uncertainty of the observations (regularizer).

        Returns
        -------

        result: torch.Tensor (MAX_N_REF, MAX_N_REF)
            The inverse of the K matrix.
        """
        n = ref_features.shape[1]
        K = (ref_features @ ref_features.swapaxes(1, 2)) ** 2
        return _torch.linalg.inv(
            K + sigma**2 * _torch.eye(n, dtype=ref_features.dtype, device=K.device)
        )

    @classmethod
    def _get_c(cls, n_ref, ref, Kinv):
        """
        Internal method to compute the coefficients of the GPR model.
        """

        mask = _torch.arange(ref.shape[1], device=n_ref.device) < n_ref[:, None]
        ref_mean = _torch.sum(ref * mask, dim=1) / n_ref
        ref_shifted = (ref - ref_mean[:, None]) * mask
        return ref_mean, (Kinv @ ref_shifted[:, :, None]).squeeze()

    def _gpr(
        self,
        mol_features: Tensor,
        ref_mean: Tensor,
        c: Tensor,
        zid: Tensor,
    ) -> Tensor:
        """
        Internal method to predict a property using Gaussian Process Regression.

        Parameters
        ----------

        mol_features: torch.Tensor (N_BATCH, N_ATOMS, N_FEAT)
            The feature vectors for each atom.

        ref_mean: torch.Tensor (N_Z,) or (N_PROPS, N_Z)
            The mean of the reference values for each species.

        c: torch.Tensor (N_Z, MAX_N_REF) or (N_PROPS, N_Z, MAX_N_REF)
            GPR coefficients. Entries beyond n_ref[i] are zeroed by
            _ref_mask at call time, so c can be updated freely by the
            training code without creating stale derived buffers.
            Several properties can be predicted at once by stacking their
            coefficients (and reference means), so that the GPR kernel is
            only evaluated once.

        zid: torch.Tensor (N_BATCH, N_ATOMS,)
            The species identity value of each atom.

        Returns
        -------

        result: torch.Tensor (N_BATCH, N_ATOMS) or (N_PROPS, N_BATCH, N_ATOMS)
            The values of the predicted property for each atom.
        """
        n_s = self._ref_features.shape[0]
        n_r = self._ref_features.shape[1]
        n_feat = self._ref_features.shape[2]
        n_batch = mol_features.shape[0]
        n_atoms = mol_features.shape[1]

        is_single = c.ndim == 2
        if is_single:
            c = c.unsqueeze(0)
            ref_mean = ref_mean.unsqueeze(0)

        # Flatten atom and batch dims, compute the kernel against all species
        # and references in a single matmul, then reshape.
        # K: (n_batch * n_atoms, n_s * n_r) -> (n_batch * n_atoms, n_s, n_r)
        mol_flat = mol_features.reshape(n_batch * n_atoms, n_feat)
        ref_flat = self._ref_features.reshape(n_s * n_r, n_feat)
        K = (mol_flat @ ref_flat.T).reshape(n_batch * n_atoms, n_s, n_r) ** 2

        # Contract with the coefficients of every property. The reference
        # mask is applied inline so the training code can update c freely.
        # result_all: (n_props, n_batch * n_atoms, n_s)
        result_all = (K.unsqueeze(0) * (c * self._ref_mask).unsqueeze(1)).sum(-1)
        result_all = result_all + ref_mean.unsqueeze(1)

        # Gather each atom's own-species result; clamp handles padding (zid == -1).
        n_props = c.shape[0]
        zid_safe = zid.clamp(min=0).reshape(1, n_batch * n_atoms, 1)
        result = result_all.gather(2, zid_safe.expand(n_props, -1, -1))
        result = result.reshape(n_props, n_batch, n_atoms) * (zid >= 0)

        return result[0] if is_single else result

    @classmethod
    def _get_r_data(cls, xyz, mask):
        """
        Internal method to calculate r_data object.

        Parameters
        ----------

        xyz: torch.Tensor (N_BATCH, N_ATOMS, 3)
            Atomic positions.

        mask: torch.Tensor (N_BATCH, N_ATOMS)
            Mask for padded coordinates

        Returns
        -------

        result: r_data object
            Tuple of the distance matrix (N_BATCH, N_ATOMS, N_ATOMS), its
            (masked) inverse (N_BATCH, N_ATOMS, N_ATOMS) and the displacement
            vectors r_i - r_j (N_BATCH, N_ATOMS, N_ATOMS, 3).
        """
        mask_mat = mask.unsqueeze(2) * mask.unsqueeze(1)

        rr_mat = xyz.unsqueeze(2) - xyz.unsqueeze(1)
        # cdist handles the zero-distance (self-interaction) gradient correctly.
        r_mat = _torch.where(mask_mat, _torch.cdist(xyz, xyz), 0.0)
        # Gradient-safe inverse: +1e-10 prevents 1/0 in the autograd graph while
        # the where ensures the actual output is zero for masked/diagonal entries.
        r_inv = _torch.where(r_mat > 0.0, 1.0 / (r_mat + 1e-10), 0.0)

        return r_mat, r_inv, rr_mat

    def _get_q(self, r_data: Tuple[Tensor, Tensor, Tensor], s, chi, q_total, mask):
        """
        Internal method that predicts MBIS charges
        (Eq. 16 in 10.1021/acs.jctc.2c00914)

        Parameters
        ----------

        r_data: r_data object (output of self._get_r_data)

        s: torch.Tensor (N_BATCH, N_ATOMS,)
            MBIS valence shell widths.

        chi: torch.Tensor (N_BATCH, N_ATOMS,)
            Electronegativities.

        q_total: torch.Tensor (N_BATCH,)
            Total charge

        mask: torch.Tensor (N_BATCH, N_ATOMS)
            Mask for padded coordinates

        Returns
        -------

        result: torch.Tensor (N_BATCH, N_ATOMS,)
            Predicted MBIS charges.
        """
        A = self._get_A_QEq(r_data, s, mask)
        b = _torch.hstack([-chi, q_total.unsqueeze(1)])
        return EMLEBase._solve(A, b)[:, :-1]

    def _get_A_QEq(self, r_data: Tuple[Tensor, Tensor, Tensor], s, mask):
        """
        Internal method, generates A matrix for charge prediction
        (Eq. 16 in 10.1021/acs.jctc.2c00914)

        Parameters
        ----------

        r_data: r_data object (output of self._get_r_data)

        s: torch.Tensor (N_BATCH, N_ATOMS,)
            MBIS valence shell widths.

        mask: torch.Tensor (N_BATCH, N_ATOMS)
            Mask for padded coordinates

        Returns
        -------

        result: torch.Tensor (N_BATCH, N_ATOMS + 1, N_ATOMS + 1)
        """
        s_gauss = s * self.a_QEq
        s2 = s_gauss**2
        s2_mat = s2.unsqueeze(2) + s2.unsqueeze(1)
        s_mat = _torch.sqrt(s2_mat + 1e-16)

        device = r_data[0].device
        dtype = r_data[0].dtype

        # Entries for pairs involving padded atoms (s = 0) are finite here,
        # since r and r_inv are zero for them, and are removed below.
        A = self._get_T0_gaussian(r_data[1], r_data[0], s_mat)

        diag_ones = _torch.ones_like(
            A.diagonal(dim1=-2, dim2=-1), dtype=dtype, device=device
        )
        inv_sqrt_pi: float = 0.5641895835477563
        new_diag = diag_ones * _torch.where(mask, inv_sqrt_pi / (s_gauss + 1e-16), 0.0)

        diag_mask = _torch.diag_embed(diag_ones)
        A = diag_mask * _torch.diag_embed(new_diag) + (1.0 - diag_mask) * A

        # Store the dimensions of A.
        n_batch, x, y = A.shape

        # An identity matrix with one more row and column than A and a zero
        # final diagonal entry, built in one step so it can be captured in a
        # CUDA graph.
        B_diag = _torch.nn.functional.pad(
            _torch.ones((n_batch, x), dtype=dtype, device=device), (0, 1)
        )
        B = _torch.diag_embed(B_diag)

        # Copy A into B.
        mask_mat = mask.unsqueeze(2) * mask.unsqueeze(1)
        B[:, :x, :y] = _torch.where(mask_mat, A, B[:, :x, :y])

        # Set last row and column to 1 (masked)
        B[:, -1, :-1] = mask.float()
        B[:, :-1, -1] = mask.float()

        return B

    @staticmethod
    def _get_T0_gaussian(t01, r, s_mat):
        """
        Internal method, calculates T0 tensor for Gaussian densities (for QEq).

        Parameters
        ----------

        t01: torch.Tensor (N_BATCH, N_ATOMS, N_ATOMS)
            T0 tensor for QM atoms.

        r: torch.Tensor (N_BATCH, N_ATOMS, N_ATOMS)
            Distance matrix for QM atoms.

        s_mat: torch.Tensor (N_BATCH, N_ATOMS, N_ATOMS)
            Matrix of Gaussian sigmas for QM atoms.

        Returns
        -------

        results: torch.Tensor (N_BATCH, N_ATOMS, N_ATOMS)
        """
        sqrt2: float = 1.4142135623730951
        return t01 * _torch.erf(r / ((s_mat + 1e-16) * sqrt2))

    @classmethod
    def _get_A_thole(cls, r_data: Tuple[Tensor, Tensor, Tensor], s, q_val, k, a_Thole):
        """
        Internal method, generates A matrix for induced dipoles prediction
        (Eq. 20 in 10.1021/acs.jctc.2c00914)

        Parameters
        ----------

        r_data: r_data object (output of self._get_r_data)

        s: torch.Tensor (N_BATCH, N_ATOMS,)
            MBIS valence shell widths.

        q_val: torch.Tensor (N_BATCH, N_ATOMS,)
            MBIS charges.

        k: torch.Tensor (N_BATCH, N_ATOMS,)
            Scaling factors for polarizabilities.

        a_Thole: float
            Thole damping factor

        Returns
        -------

        result: torch.Tensor (N_BATCH, N_ATOMS * 3, N_ATOMS * 3)
            The A matrix for induced dipoles prediction.
        """
        v = -60 * q_val * s**3
        alpha = v * k

        alphap = alpha * a_Thole
        alphap_mat = alphap.unsqueeze(2) * alphap.unsqueeze(1)

        au3 = _torch.where(
            alphap_mat > 0, r_data[0] ** 3 / _torch.sqrt(alphap_mat + 1e-16), 0.0
        )

        A = cls._get_minus_T2_thole(r_data[1], r_data[2], au3)

        # Replace the diagonal with the inverse polarizabilities, blocking the
        # spurious gradient of the T2 diagonal (cdist doesn't give exactly zero
        # self-distances for larger systems).
        n_batch, n_atoms = alpha.shape
        alpha3 = alpha.unsqueeze(-1).expand(n_batch, n_atoms, 3).reshape(n_batch, -1)
        new_diag = _torch.where(alpha3 > 0, 1.0 / (alpha3 + 1e-16), 1.0)
        is_diag = _torch.eye(A.shape[-1], dtype=_torch.bool, device=A.device)

        return _torch.where(is_diag, _torch.diag_embed(new_diag), A)

    @staticmethod
    def _get_minus_T2_thole(r_inv: Tensor, rr: Tensor, au3: Tensor) -> Tensor:
        """
        Internal method, calculates minus the T2 tensor with Thole damping
        (the off-diagonal part of the A matrix for induced dipoles).

        Parameters
        ----------

        r_inv: torch.Tensor (N_BATCH, N_ATOMS, N_ATOMS)
            Inverse distance matrix (r_data[1]).

        rr: torch.Tensor (N_BATCH, N_ATOMS, N_ATOMS, 3)
            Displacement vectors r_i - r_j (r_data[2]).

        au3: torch.Tensor (N_BATCH, N_ATOMS, N_ATOMS)
            Scaled distance matrix (see _get_A_thole).

        Returns
        -------

        result: torch.Tensor (N_BATCH, N_ATOMS * 3, N_ATOMS * 3)
        """
        n_batch, n_atoms = r_inv.shape[:2]

        # Thole damping factors for the r^-3 and r^-5 components.
        exp_au3 = _torch.exp(-au3)
        lam3 = 1 - exp_au3
        lam5 = 1 - (1 + au3) * exp_au3

        # The 3x3 block of T2 for atoms (i, j) is
        #     -lam3 / r^3 * I + 3 * lam5 / r^5 * outer(r_ij, r_ij).
        # Build minus T2 as a (N_BATCH, N_ATOMS, 3, N_ATOMS, 3) tensor from
        # the compact (N_BATCH, N_ATOMS, N_ATOMS) coefficients.
        r_inv3 = r_inv**3
        c3 = lam3 * r_inv3
        c5 = 3 * lam5 * r_inv3 * r_inv**2
        eye = _torch.eye(3, dtype=r_inv.dtype, device=r_inv.device)
        minus_T2 = c3.unsqueeze(2).unsqueeze(4) * eye.unsqueeze(1) - (
            c5.unsqueeze(-1) * rr
        ).transpose(2, 3).unsqueeze(-1) * rr.unsqueeze(2)

        return minus_T2.reshape(n_batch, n_atoms * 3, n_atoms * 3)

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

        mesh_data: mesh_data object (output of self._get_mesh_data)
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

        vpot_q_core = EMLEBase._get_vpot_q(q_core, mesh_data[0])
        vpot_q_val = EMLEBase._get_vpot_q(q_val, mesh_data[1])
        vpot_static = vpot_q_core + vpot_q_val
        if mu is not None:
            vpot_mu = EMLEBase._get_vpot_mu(mu, mesh_data[2])
            vpot_static = vpot_static + vpot_mu
        if theta is not None:
            vpot_theta = EMLEBase._get_vpot_theta(
                theta, mesh_data[0], mesh_data[2], mesh_data[3]
            )
            vpot_static = vpot_static + vpot_theta
        return _torch.sum(vpot_static * charges_mm, dim=1)

    @staticmethod
    def get_induced_energy(
        A_thole: Tensor,
        charges_mm: Tensor,
        s: Tensor,
        mesh_data: Tuple[Tensor, Tensor, Tensor, Tensor],
        mask: Tensor,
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

        mesh_data: mesh_data object (output of self._get_mesh_data)
            Mesh data object.

        mask: torch.Tensor (N_BATCH, MAX_QM_ATOMS)
            Mask for padded coordinates.

        Returns
        -------

        result: torch.Tensor (N_BATCH,)
            Induced electrostatic energy.
        """
        mu_ind = EMLEBase._get_mu_ind(A_thole, mesh_data, charges_mm, s, mask)
        vpot_ind = EMLEBase._get_vpot_mu(mu_ind, mesh_data[2])
        return _torch.sum(vpot_ind * charges_mm, dim=1) * 0.5

    @staticmethod
    def get_isotropic_polarizabilities_thole(
        A_thole: Tensor, mask: Optional[Tensor] = None
    ) -> Tensor:
        """
        Calculate the isotropic atomic polarizabilities from the A_thole
        tensor. The polarizability of an atom is one third of the trace of
        the sum over all atoms of the corresponding 3x3 blocks of the inverse
        of A_thole, i.e. of its molecular dipole response to a uniform field.

        Parameters
        ----------

        A_thole: torch.Tensor (N_BATCH, N_QM_ATOMS * 3, N_QM_ATOMS * 3)
            The A matrix for induced dipoles prediction.

        mask: torch.Tensor (N_BATCH, N_QM_ATOMS), optional
            Mask for padded coordinates. If given, the polarizabilities of
            padded atoms are set to zero, otherwise they are equal to one.

        Returns
        -------

        result: torch.Tensor (N_BATCH, N_QM_ATOMS)
            The isotropic atomic polarizabilities in Bohr^3.
        """
        n_batch = A_thole.shape[0]
        n_atoms = A_thole.shape[1] // 3

        # Solve for the response to a uniform unit field along each Cartesian
        # axis, rather than computing the full inverse of A_thole.
        fields = _torch.eye(3, dtype=A_thole.dtype, device=A_thole.device)
        fields = fields.repeat(n_atoms, 1).expand(n_batch, -1, -1)
        mu = EMLEBase._solve(A_thole, fields).reshape(n_batch, n_atoms, 3, 3)

        alpha = _torch.diagonal(mu, dim1=2, dim2=3).sum(dim=-1) / 3.0

        # Use a selection rather than a product, so that a non-finite gradient
        # of a later operation on the zeros of the padded atoms is discarded.
        if mask is not None:
            alpha = _torch.where(mask, alpha, _torch.zeros_like(alpha))

        return alpha

    @staticmethod
    def _get_mu_ind(
        A: Tensor,
        mesh_data: Tuple[Tensor, Tensor, Tensor, Tensor],
        q: Tensor,
        s: Tensor,
        mask: Tensor,
    ) -> Tensor:
        """
        Internal method, calculates induced atomic dipoles
        (Eq. 20 in 10.1021/acs.jctc.2c00914)

        Parameters
        ----------

        A: torch.Tensor (N_BATCH, MAX_QM_ATOMS * 3, MAX_QM_ATOMS * 3)
            The A matrix for induced dipoles prediction.

        mesh_data: mesh_data object (output of self._get_mesh_data)

        q: torch.Tensor (N_BATCH, MAX_MM_ATOMS,)
            MM point charges.

        s: torch.Tensor (N_BATCH, N_QM_ATOMS,)
            MBIS valence shell widths.

        q_val: torch.Tensor (N_BATCH, N_QM_ATOMS,)
            MBIS valence charges.

        mask: torch.Tensor (N_BATCH, N_QM_ATOMS)
            Mask for padded coordinates.

        Returns
        -------

        result: torch.Tensor (N_BATCH, MAX_QM_ATOMS, 3)
            Array of induced dipoles
        """

        # Padding atoms get unit distances and widths to keep gradients finite.
        r = _torch.where(mask, mesh_data[3], 1.0)
        s = _torch.where(mask, s.unsqueeze(2), 1.0)
        f1 = _torch.where(mask, EMLEBase._get_f1_slater(r, s * 2.0), 0.0)
        # Combine the scalar weights first, so the (N_BATCH, N_QM_ATOMS,
        # N_MM_ATOMS, 3) T1 tensor is only multiplied once.
        w = f1 * q.unsqueeze(1)
        fields = _torch.sum(mesh_data[2] * w.unsqueeze(-1), dim=2).reshape(len(s), -1)

        mu_ind = EMLEBase._solve(A, fields)
        return mu_ind.reshape((mu_ind.shape[0], -1, 3))

    @staticmethod
    def _solve(A: Tensor, b: Tensor) -> Tensor:
        """
        Internal method to solve the linear systems A x = b.

        On CUDA, the check for singular matrices is skipped: it copies an error
        flag to the host on every call, which synchronises the device and
        prevents capturing the model in a CUDA graph. A singular matrix then
        gives non-finite results rather than an exception.

        Parameters
        ----------

        A: torch.Tensor (N_BATCH, N, N)
            The matrices.

        b: torch.Tensor (N_BATCH, N)
            The right-hand sides.

        Returns
        -------

        result: torch.Tensor (N_BATCH, N)
            The solutions.
        """
        if A.is_cuda:
            return _torch.linalg.solve_ex(A, b)[0]
        return _torch.linalg.solve(A, b)

    @staticmethod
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

    @staticmethod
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

    @staticmethod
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

    @staticmethod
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
        T0_slater = _torch.where(pair, EMLEBase._get_T0_slater(r, s), 0.0)
        T1 = rr * (-(r_inv**3)).unsqueeze(-1)

        return r_inv, T0_slater, T1, r

    @staticmethod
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

    @staticmethod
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
