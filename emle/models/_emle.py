# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""EMLE model implementation."""

__author__ = "Lester Hedges"
__email__ = "lester.hedges@gmail.com"

__all__ = ["EMLE"]

import os as _os
from typing import Dict, Final, Optional, Union

import numpy as _np
import scipy.io as _scipy_io
import torch as _torch
import torchani as _torchani
from loguru import logger as _logger
from torch import Tensor

from ._emle_base import EMLEBase as _EMLEBase
from ._utils import (
    _apply_cutoff,
    _box_too_small,
    _sanitize_alpha_mode,
    _warn_box_too_small,
)
from .interactions import Electrostatics as _Electrostatics
from .interactions import LennardJones as _LennardJones


class EMLE(_torch.nn.Module):
    """
    Torch model for predicting static and induced EMLE energy components,
    and optionally the Lennard-Jones energy between the QM and MM atoms.
    """

    # Class attributes.

    # A flag for type inference. TorchScript doesn't support inheritance, so
    # we need to check for an object of type torch.nn.Module, and that it has
    # the required _is_emle attribute.
    _is_emle: Final[bool] = True

    # Store the list of supported species.
    _species = [1, 6, 7, 8, 16]

    # The properties are only available before the model is scripted.
    __jit_unused_properties__ = ["cutoff", "switch_width"]

    def __init__(
        self,
        model=None,
        method="electrostatic",
        alpha_mode="fixed",
        qm_charge=0,
        mm_charges=None,
        cutoff=None,
        switch_width=0.2,
        device=None,
        dtype=None,
        create_aev_calculator=True,
        dense_aev=False,
        use_fused_ops=False,
        dispersion_mode=None,
        mm_sigma=None,
        mm_epsilon=None,
        lj_cutoff=None,
        lj_switch_distance=None,
        lj_correction_sigma=None,
        lj_correction_epsilon=None,
        damp_induced_field=True,
    ):
        """
        Constructor.

        Parameters
        ----------

        model: str
            Path to a custom EMLE model parameter file. If None, then the
            default model for the specified 'alpha_mode' will be used.

        method: str
            The desired embedding method. Options are:
                "electrostatic":
                    Full ML electrostatic embedding.
                "mechanical":
                    ML predicted charges for the core, but zero valence charge.
                "nonpol":
                    Non-polarisable ML embedding. Here the induced component of
                    the potential is zeroed.
                "mm":
                    MM charges are used for the core charge and valence charges
                    are set to zero. If this option is specified then the user
                    should also specify the MM charges for atoms in the QM
                    region.

        alpha_mode: str
            How atomic polarizabilities are calculated.
                "fixed":
                    one volume scaling factor is used for each species
                "flexible":
                    scaling factors are obtained with GPR using the values learned
                    for each reference environment

        qm_charge: int
            The charge on the QM region. This can also be passed when calling
            the forward method. The non-default value will take precendence.

        mm_charges: List[float], Tuple[Float], numpy.ndarray, torch.Tensor
            List of MM charges for atoms in the QM region in units of mod
            electron charge. This is required if the 'mm' method is specified.

        cutoff: float
            The QM/MM cutoff distance in Angstrom. This is only used when
            'preprocess' or 'use_switching_function' is requested when
            calling the forward method, in which case it is required. MM
            atoms further than this distance from the nearest QM atom will
            not contribute to the embedding.

        switch_width: float
            The fraction of 'cutoff' over which the switching function (if
            requested) scales the MM charges smoothly to zero, i.e. the
            switching region is [(1 - switch_width) * cutoff, cutoff].

        device: torch.device
            The device on which to run the model.

        dtype: torch.dtype
            The data type to use for the models floating point tensors.

        create_aev_calculator: bool
            Whether to create an AEV calculator instance. This can be set
            to False for derived classes that already have an AEV calculator,
            e.g. ANI2xEMLE. In that case, it's possible to hook the AEV
            calculator to avoid duplicating the computation.

        dense_aev: bool
            Whether to compute the AEVs with a dense implementation (all atom
            pairs and triples) instead of TorchANI. This gives the same
            results and allows the model to be captured in a CUDA graph (for
            example with OpenMM-Torch's 'useCUDAGraphs' property), which
            removes almost all of the per-call overhead on GPUs. Its cost and
            memory grow with the cube of the number of QM atoms, so it is
            intended for small QM regions (up to ~60 atoms). For batched
            inputs, PyTorch may solve some batched linear systems with MAGMA,
            which cannot be captured; calling
            torch.backends.cuda.preferred_linalg_library("cusolver") before
            capturing avoids this.

        use_fused_ops: bool
            Whether to use the fused C++/CUDA operators (see emle._ops) for the
            QM/MM electrostatics and, on CUDA devices, the AEVs. They give the
            same results (and finite gradients for zero-padded batches), are
            several times faster, use much less memory and can be captured in
            a CUDA graph. They are compiled on first use, which requires a C++
            compiler and, for CUDA, a CUDA toolkit (CUDA_HOME). Only first
            derivatives are supported. A scripted model that uses them can
            only be loaded in a Python process that has loaded them.

        dispersion_mode: str
            How the dispersion and exchange-repulsion interaction between the
            QM and MM atoms is calculated. The Lennard-Jones options below are
            only valid with "lj".

            Options are:
                None:
                    The interaction is not calculated.
                "lj":
                    Lennard-Jones interaction with Lorentz-Berthelot combining
                    rules. The parameters of the QM atoms are derived from
                    their predicted dispersion coefficients and
                    polarizabilities, which requires a model with dispersion
                    parameters ('c6_Z' and 'c6_ref'). If the model has a
                    'polar_h_fold' parameter, part of the dispersion
                    coefficient of each polar hydrogen is moved to the atom
                    it is bonded to (see set_polar_h_bonds). For the 'mm'
                    method, 'mm_sigma' and 'mm_epsilon' are used instead. The
                    parameters of the MM atoms are passed to the forward
                    method, which then returns the Lennard-Jones energy as a
                    third component.

        mm_sigma: List[float], Tuple[float], numpy.ndarray, torch.Tensor
            Lennard-Jones sigma for atoms in the QM region in Angstrom, the
            counterpart of 'mm_charges'. This is required if 'dispersion_mode'
            is "lj" and the 'mm' method is specified. It is not used by the
            other methods, and is not allowed if 'dispersion_mode' is None.

        mm_epsilon: List[float], Tuple[float], numpy.ndarray, torch.Tensor
            Lennard-Jones epsilon for atoms in the QM region in Hartree, the
            counterpart of 'mm_charges'. This is required if 'dispersion_mode'
            is "lj" and the 'mm' method is specified. It is not used by the
            other methods, and is not allowed if 'dispersion_mode' is None.

        lj_cutoff: float
            The cutoff distance for the Lennard-Jones interaction in
            Angstrom. If None, all pairs of QM and MM atoms passed to the
            forward method contribute.

        lj_switch_distance: float
            The distance in Angstrom at which the Lennard-Jones interaction
            starts to be switched off, reaching zero at 'lj_cutoff'. If None,
            the interaction is truncated at 'lj_cutoff'. Requires 'lj_cutoff'.

        lj_correction_sigma: List[float], Tuple[float], numpy.ndarray, torch.Tensor
            Lennard-Jones sigma, in Angstrom, of all MM atoms of the system,
            i.e. excluding the QM region. If specified, a long-range
            correction for the interactions beyond the cutoff is added to the
            Lennard-Jones energy whenever a cell is passed to the forward
            method. Requires 'lj_cutoff' and 'lj_correction_epsilon'.

        lj_correction_epsilon: List[float], Tuple[float], numpy.ndarray, torch.Tensor
            Lennard-Jones epsilon, in Hartree, of all MM atoms of the system,
            i.e. excluding the QM region.

        damp_induced_field: bool
            Whether the field of the MM charges that induces the dipoles of
            the QM atoms is damped with the Slater factor of the valence
            densities (Eq. 20 in 10.1021/acs.jctc.2c00914). If False, the
            field of the bare point charges is used, which is needed for
            models that were parametrised with an undamped field. This only
            affects the induced energy of the "electrostatic" method and must
            be True when 'use_fused_ops' is True.
        """

        # Call the base class constructor.
        super().__init__()

        if method is None:
            method = "electrostatic"
        if not isinstance(method, str):
            raise TypeError("'method' must be of type 'str'")
        method = method.lower().replace(" ", "")
        if method not in ["electrostatic", "mechanical", "nonpol", "mm"]:
            raise ValueError(
                "'method' must be 'electrostatic', 'mechanical', 'nonpol', or 'mm'"
            )
        self._method = method

        self._alpha_mode = _sanitize_alpha_mode(alpha_mode)

        if not isinstance(qm_charge, int):
            raise TypeError("'qm_charge' must be of type 'int'")
        self._qm_charge = qm_charge

        if method == "mm":
            if mm_charges is None:
                raise ValueError("MM charges must be provided for the 'mm' method")
            if isinstance(mm_charges, (list, tuple)):
                mm_charges = _np.array(mm_charges)
            elif isinstance(mm_charges, _torch.Tensor):
                mm_charges = mm_charges.cpu().numpy()
            if not isinstance(mm_charges, _np.ndarray):
                raise TypeError("'mm_charges' must be of type 'numpy.ndarray'")
            if mm_charges.dtype != _np.float64:
                raise ValueError("'mm_charges' must be of type 'numpy.float64'")
            if mm_charges.ndim != 1:
                raise ValueError("'mm_charges' must be a 1D array")

        if dispersion_mode is not None:
            if not isinstance(dispersion_mode, str):
                raise TypeError("'dispersion_mode' must be of type 'str'")
            dispersion_mode = dispersion_mode.lower().replace(" ", "")
            if dispersion_mode != "lj":
                raise ValueError("'dispersion_mode' must be None or 'lj'")

        if dispersion_mode is None:
            for name, value in (
                ("mm_sigma", mm_sigma),
                ("mm_epsilon", mm_epsilon),
                ("lj_cutoff", lj_cutoff),
                ("lj_switch_distance", lj_switch_distance),
                ("lj_correction_sigma", lj_correction_sigma),
                ("lj_correction_epsilon", lj_correction_epsilon),
            ):
                if value is not None:
                    raise ValueError(f"'{name}' requires 'dispersion_mode' to be 'lj'")
        elif method == "mm":
            if mm_sigma is None or mm_epsilon is None:
                raise ValueError(
                    "'mm_sigma' and 'mm_epsilon' must be provided for the "
                    "'mm' method when 'dispersion_mode' is 'lj'"
                )
            mm_sigma = self._to_lj_array(mm_sigma, "mm_sigma")
            mm_epsilon = self._to_lj_array(mm_epsilon, "mm_epsilon")
            if (
                mm_sigma.shape != mm_charges.shape
                or mm_epsilon.shape != mm_charges.shape
            ):
                raise ValueError(
                    "'mm_sigma' and 'mm_epsilon' must have the same length as "
                    "'mm_charges'"
                )

        if switch_width is None:
            raise TypeError("'switch_width' must be of type 'float'")
        self.set_cutoff(cutoff, switch_width)

        if model is not None:
            if not isinstance(model, str):
                raise TypeError("'model' must be of type 'str'")

            # Convert to an absolute path.
            abs_model = _os.path.abspath(model)

            if not _os.path.isfile(abs_model):
                raise IOError(f"Unable to locate EMLE embedding model file: '{model}'")
            self._model = abs_model
        else:
            # Set to None as this will be used in any calculator configuration.
            self._model = None

            from .._resources import _fetch_default_model

            try:
                model = _fetch_default_model()
            except Exception as e:
                raise IOError(
                    f"Unable to download the default EMLE embedding model: {e}"
                ) from e

        if device is not None:
            if not isinstance(device, _torch.device):
                raise TypeError("'device' must be of type 'torch.device'")
        else:
            device = _torch.get_default_device()

        if not isinstance(use_fused_ops, bool):
            raise TypeError("'use_fused_ops' must be of type 'bool'")
        if use_fused_ops:
            from .._ops import load_ops

            with_cuda = load_ops()
            if device.type == "cuda" and not with_cuda:
                raise RuntimeError(
                    "The fused EMLE operators were built without CUDA support. "
                    "Set CUDA_HOME to a CUDA toolkit matching PyTorch's to use "
                    "them on CUDA devices."
                )
        self._use_fused_ops = use_fused_ops

        if dtype is not None:
            if not isinstance(dtype, _torch.dtype):
                raise TypeError("'dtype' must be of type 'torch.dtype'")
        else:
            dtype = _torch.get_default_dtype()

        # Load the model parameters.
        try:
            params = _scipy_io.loadmat(model, squeeze_me=True)
        except:
            raise IOError(f"Unable to load model parameters from: '{model}'")

        # The fraction of its dispersion coefficient kept by a polar hydrogen,
        # and the elements whose bonded hydrogens are polar (optional).
        polar_h_fold = None
        polar_h_partners = None
        if dispersion_mode == "lj" and method != "mm":
            if "c6_Z" not in params or "c6_ref" not in params:
                raise ValueError(
                    "'dispersion_mode' is 'lj' but the model has no dispersion "
                    "parameters ('c6_Z' and 'c6_ref')"
                )
            if "polar_h_fold" in params:
                polar_h_fold = params["polar_h_fold"]
                polar_h_partners = params.get("polar_h_partners")

        q_core = _torch.tensor(params["q_core"], dtype=dtype, device=device)
        aev_mask = _torch.tensor(params["aev_mask"], dtype=_torch.bool, device=device)
        n_ref = _torch.tensor(params["n_ref"], dtype=_torch.int64, device=device)
        ref_features = _torch.tensor(params["ref_aev"], dtype=dtype, device=device)

        emle_params = {
            "a_QEq": _torch.tensor(params["a_QEq"], dtype=dtype, device=device),
            "a_Thole": _torch.tensor(params["a_Thole"], dtype=dtype, device=device),
            "ref_values_s": _torch.tensor(params["s_ref"], dtype=dtype, device=device),
            "ref_values_chi": _torch.tensor(
                params["chi_ref"], dtype=dtype, device=device
            ),
            "k_Z": _torch.tensor(params["k_Z"], dtype=dtype, device=device),
            "sqrtk_ref": (
                _torch.tensor(params["sqrtk_ref"], dtype=dtype, device=device)
                if "sqrtk_ref" in params
                else None
            ),
            "c6_Z": (
                _torch.tensor(params["c6_Z"], dtype=dtype, device=device)
                if "c6_Z" in params
                else None
            ),
            "ref_values_c6": (
                _torch.tensor(params["c6_ref"], dtype=dtype, device=device)
                if "c6_ref" in params
                else None
            ),
            "ref_values_sigma_scale": (
                _torch.tensor(params["sigma_scale_ref"], dtype=dtype, device=device)
                if "sigma_scale_ref" in params
                else None
            ),
        }

        if method == "mm":
            q_core_mm = _torch.tensor(mm_charges, dtype=dtype, device=device)
        else:
            q_core_mm = _torch.empty(0, dtype=dtype, device=device)

        # Store the current device.
        self._device = device

        # The MM Lennard-Jones parameters of the QM atoms, in Angstrom and
        # Hartree. These are only stored if they are used.
        if dispersion_mode == "lj" and method == "mm":
            mm_sigma = _torch.tensor(mm_sigma, dtype=dtype, device=device)
            mm_epsilon = _torch.tensor(mm_epsilon, dtype=dtype, device=device)
        else:
            mm_sigma = None
            mm_epsilon = None

        # Register constants as buffers.
        self.register_buffer("_q_core_mm", q_core_mm)
        self.register_buffer("_mm_sigma", mm_sigma)
        self.register_buffer("_mm_epsilon", mm_epsilon)

        if not isinstance(create_aev_calculator, bool):
            raise TypeError("'create_aev_calculator' must be of type 'bool'")

        # Create an AEV calculator to perform the feature calculations.
        from ._emle_aev_computer import EMLEAEVComputer

        num_species = int(params.get("computer_n_species", len(n_ref)))
        if create_aev_calculator:
            if not isinstance(dense_aev, bool):
                raise TypeError("'dense_aev' must be of type 'bool'")
            emle_aev_computer = EMLEAEVComputer(
                mask=aev_mask,
                num_species=num_species,
                zid_map=params.get("zid_map"),
                device=device,
                dtype=dtype,
                dense=dense_aev,
                fused=use_fused_ops,
            )
        else:
            emle_aev_computer = EMLEAEVComputer(
                is_external=True,
                num_species=num_species,
                mask=aev_mask,
                zid_map=params.get("zid_map"),
                device=device,
            )

        # Create empty attributes to store the inputs to the forward method.
        self._atomic_numbers = _torch.empty(0, dtype=_torch.int64, device=device)
        self._charges_mm = _torch.empty(0, dtype=dtype, device=device)
        self._xyz_qm = _torch.empty(0, 3, dtype=dtype, device=device)
        self._xyz_mm = _torch.empty(0, 3, dtype=dtype, device=device)
        self._sigma_mm = _torch.empty(0, dtype=dtype, device=device)
        self._epsilon_mm = _torch.empty(0, dtype=dtype, device=device)

        # Create the base EMLE model.
        self._emle_base = _EMLEBase(
            emle_params,
            n_ref,
            ref_features,
            q_core,
            emle_aev_computer=emle_aev_computer,
            alpha_mode=self._alpha_mode,
            species=params.get("species", self._species),
            device=device,
            dtype=dtype,
        )

        # Create the electrostatic interaction.
        self._electrostatics = _Electrostatics(
            method=self._method,
            use_fused_ops=self._use_fused_ops,
            damp_induced_field=damp_induced_field,
        )

        # Create the Lennard-Jones interaction, which works in atomic units.
        if dispersion_mode == "lj":
            ANGSTROM_TO_BOHR = 1.8897261258369282
            if lj_cutoff is not None:
                lj_cutoff = lj_cutoff * ANGSTROM_TO_BOHR
            if lj_switch_distance is not None:
                lj_switch_distance = lj_switch_distance * ANGSTROM_TO_BOHR
            if lj_correction_sigma is not None:
                lj_correction_sigma = (
                    self._to_lj_array(lj_correction_sigma, "lj_correction_sigma")
                    * ANGSTROM_TO_BOHR
                )
            self._lj = _LennardJones(
                cutoff=lj_cutoff,
                switch_distance=lj_switch_distance,
                sigma_env=lj_correction_sigma,
                epsilon_env=lj_correction_epsilon,
                polar_h_fold=polar_h_fold,
                polar_h_partners=polar_h_partners,
                dtype=dtype,
            ).to(device)
        else:
            self._lj = None

    @property
    def cutoff(self):
        """
        The QM/MM cutoff distance in Angstrom, or None if there is no cutoff.
        """
        return self._cutoff

    @property
    def switch_width(self):
        """
        The fraction of the cutoff over which the switching function is
        applied.
        """
        return self._switch_width

    @_torch.jit.unused
    def set_cutoff(self, cutoff, switch_width=None):
        """
        Set the QM/MM cutoff and, optionally, the width of the switching
        function. This should be called before the model is scripted.

        Parameters
        ----------

        cutoff: float
            The QM/MM cutoff distance in Angstrom, or None for no cutoff.

        switch_width: float
            The fraction of 'cutoff' over which the switching function (if
            requested) scales the MM charges smoothly to zero. If None, the
            current value is kept.
        """
        if cutoff is not None:
            if not isinstance(cutoff, (int, float)):
                raise TypeError("'cutoff' must be of type 'float'")
            if cutoff <= 0.0:
                raise ValueError("'cutoff' must be greater than zero")
            cutoff = float(cutoff)

        if switch_width is not None:
            if not isinstance(switch_width, (int, float)):
                raise TypeError("'switch_width' must be of type 'float'")
            if not 0.0 < switch_width <= 1.0:
                raise ValueError("'switch_width' must be in the range (0, 1]")
            self._switch_width = float(switch_width)

        self._cutoff = cutoff
        self._box_warned = False

    def _check_box(
        self, atomic_numbers: Tensor, xyz_qm: Tensor, cell: Optional[Tensor]
    ):
        """
        Warn once if the cell is too small for the cutoff and the QM region,
        which must be whole.
        """
        cutoff = self._cutoff
        if cutoff is not None and not self._box_warned:
            if _box_too_small(atomic_numbers, xyz_qm, cell, cutoff):
                _warn_box_too_small()
                self._box_warned = True

    @staticmethod
    def _to_lj_array(values, name):
        """
        Internal method, converts Lennard-Jones parameters passed to the
        constructor to a one-dimensional NumPy array.

        Parameters
        ----------

        values: List[float], Tuple[float], numpy.ndarray, torch.Tensor
            The Lennard-Jones parameters.

        name: str
            The name of the argument, used in error messages.

        Returns
        -------

        result: numpy.ndarray
            The parameters as an array of type numpy.float64.
        """
        if isinstance(values, _torch.Tensor):
            values = values.detach().cpu().numpy()
        values = _np.array(values, dtype=_np.float64)
        if values.ndim != 1:
            raise ValueError(f"'{name}' must be a 1D array")
        return values

    def set_polar_h_bonds(self, bonds):
        """
        Set the bonds of the QM region, which are used to find the polar
        hydrogens when the model has a 'polar_h_fold' parameter and
        'dispersion_mode' is "lj". An empty list means there are no bonds.
        Call this method before converting the model to TorchScript.
        This does nothing if 'dispersion_mode' is None.

        Parameters
        ----------

        bonds: List[Tuple[int, int]], numpy.ndarray, torch.Tensor (N_BONDS, 2)
            The indices of the atoms of each bond, within the QM region.
        """
        if self._lj is None:
            _logger.debug(
                "The bonds of the QM region are not used without Lennard-Jones "
                "embedding."
            )
            return
        self._lj.set_polar_h_bonds(bonds)

    def to(self, *args, **kwargs):
        """
        Performs Tensor dtype and/or device conversion on the model.
        """
        self._q_core_mm = self._q_core_mm.to(*args, **kwargs)
        if self._mm_sigma is not None and self._mm_epsilon is not None:
            self._mm_sigma = self._mm_sigma.to(*args, **kwargs)
            self._mm_epsilon = self._mm_epsilon.to(*args, **kwargs)
        if self._lj is not None:
            self._lj = self._lj.to(*args, **kwargs)
        self._emle_base = self._emle_base.to(*args, **kwargs)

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
        self._q_core_mm = self._q_core_mm.cuda(**kwargs)
        if self._mm_sigma is not None and self._mm_epsilon is not None:
            self._mm_sigma = self._mm_sigma.cuda(**kwargs)
            self._mm_epsilon = self._mm_epsilon.cuda(**kwargs)
        if self._lj is not None:
            self._lj = self._lj.cuda(**kwargs)
        self._emle_base = self._emle_base.cuda(**kwargs)

        # Update the device attribute.
        self._device = self._q_core_mm.device

        return self

    def cpu(self, **kwargs):
        """
        Move all model parameters and buffers to CPU memory.
        """
        self._q_core_mm = self._q_core_mm.cpu(**kwargs)
        if self._mm_sigma is not None and self._mm_epsilon is not None:
            self._mm_sigma = self._mm_sigma.cpu(**kwargs)
            self._mm_epsilon = self._mm_epsilon.cpu(**kwargs)
        if self._lj is not None:
            self._lj = self._lj.cpu(**kwargs)
        self._emle_base = self._emle_base.cpu()

        # Update the device attribute.
        self._device = self._q_core_mm.device

        return self

    def double(self):
        """
        Casts all floating point model parameters and buffers to float64 precision.
        """
        self._q_core_mm = self._q_core_mm.double()
        if self._mm_sigma is not None and self._mm_epsilon is not None:
            self._mm_sigma = self._mm_sigma.double()
            self._mm_epsilon = self._mm_epsilon.double()
        if self._lj is not None:
            self._lj = self._lj.double()
        self._emle_base = self._emle_base.double()
        return self

    def float(self):
        """
        Casts all floating point model parameters and buffers to float32 precision.
        """
        self._q_core_mm = self._q_core_mm.float()
        if self._mm_sigma is not None and self._mm_epsilon is not None:
            self._mm_sigma = self._mm_sigma.float()
            self._mm_epsilon = self._mm_epsilon.float()
        if self._lj is not None:
            self._lj = self._lj.float()
        self._emle_base = self._emle_base.float()
        return self

    def forward(
        self,
        atomic_numbers: Tensor,
        charges_mm: Tensor,
        xyz_qm: Tensor,
        xyz_mm: Tensor,
        cell: Optional[Tensor] = None,
        qm_charge: Union[int, Tensor] = 0,
        external_params: Optional[Dict[str, Tensor]] = None,
        preprocess: bool = False,
        use_switching_function: bool = False,
        sigma_mm: Optional[Tensor] = None,
        epsilon_mm: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Computes the static and induced EMLE energy components, and the
        Lennard-Jones energy if 'dispersion_mode' is "lj".

        Parameters
        ----------

        atomic_numbers: torch.Tensor (N_QM_ATOMS,) or (BATCH, N_QM_ATOMS)
            Atomic numbers of QM atoms.

        charges_mm: torch.Tensor (max_mm_atoms,) or (BATCH, max_mm_atoms)
            MM point charges in atomic units.

        xyz_qm: torch.Tensor (N_QM_ATOMS, 3) or (BATCH, N_QM_ATOMS, 3)
            Positions of QM atoms in Angstrom.

        xyz_mm: torch.Tensor (N_MM_ATOMS, 3) or (BATCH, N_MM_ATOMS, 3)
            Positions of MM atoms in Angstrom.

        cell: torch.Tensor (3, 3) or (BATCH, 3, 3), optional
            The simulation cell vectors in Angstrom.

        qm_charge: int or torch.Tensor (BATCH,)
            The charge on the QM region.

        external_params: Optional[Dict[str, torch.Tensor]]
            Pre-computed EMLE parameters supplied by an external model (for
            example MACEEMLEJoint, where MACE predicts these quantities). When
            provided, they replace the values that EMLEBase would otherwise
            predict internally. Required keys and shapes:

                's': torch.Tensor (1, N_QM_ATOMS)
                    Valence widths.
                'q_core': torch.Tensor (1, N_QM_ATOMS)
                    Core charges.
                'q_val': torch.Tensor (1, N_QM_ATOMS)
                    Valence charges.
                'a_Thole': torch.Tensor (scalar)
                    Thole damping parameter.
                'k_Z': torch.Tensor (N_SPECIES,)
                    Per-species alpha/volume ratios.
                'mu': Optional[torch.Tensor] (1, N_QM_ATOMS, 3)
                    Static atomic dipoles (optional; included in the static
                    energy when present).
                'theta': Optional[torch.Tensor] (1, N_QM_ATOMS, 3, 3)
                    Static atomic quadrupoles (optional; symmetric traceless
                    Cartesian, included in the static energy when present).
                'k_alpha': Optional[torch.Tensor] (1, N_QM_ATOMS)
                    Per-atom polarizability correction (optional; multiplies the
                    per-species 'k_Z' ratio in the induced/Thole energy when
                    present, enabling environment-dependent polarizability).

            When None, 's', 'q_core', 'q_val', and the Thole tensor are
            predicted by EMLEBase (original behaviour).

        preprocess: bool
            Whether to pre-process the input coordinates.
            This makes whole the QM region, re-images the MM atoms
            to their minimum image position with respect to the QM region
            centre, and applies a hard distance cutoff, zeroing the charges
            of MM atoms further than 'cutoff' (set in the constructor) from
            the nearest QM atom. Requires 'cutoff' to have been set when the
            model was created. If 'cell' is None the system is treated as
            non-periodic: the QM region is assumed to already be whole, no
            re-imaging is performed, and only the cutoff is applied.

        use_switching_function: bool
            Whether to scale the MM charges using a smooth switching
            function.
            Requires 'cutoff' to have been set when the model was created.

        sigma_mm: torch.Tensor (N_MM_ATOMS,) or (BATCH, N_MM_ATOMS)
            Lennard-Jones sigma of the MM atoms in Angstrom, in the order of
            'charges_mm'. Required if 'dispersion_mode' is "lj", and not
            allowed otherwise.

        epsilon_mm: torch.Tensor (N_MM_ATOMS,) or (BATCH, N_MM_ATOMS)
            Lennard-Jones epsilon of the MM atoms in Hartree, in the order of
            'charges_mm'. MM atoms with a zero epsilon, e.g. virtual sites
            and padding, have no Lennard-Jones interaction. Required if
            'dispersion_mode' is "lj", and not allowed otherwise.

        Returns
        -------

        result: torch.Tensor (2,) or (2, BATCH)
            The static and induced EMLE energy components in Hartree. If
            'dispersion_mode' is "lj", the shape is (3,) or (3, BATCH) and
            the third component is the Lennard-Jones energy between the QM
            and MM atoms in Hartree, including the long-range correction if
            it was requested and 'cell' is passed. The correction depends
            on the full environment, including when the local MM list is
            empty.
        """
        # Store the inputs as internal attributes.
        self._atomic_numbers = atomic_numbers
        self._charges_mm = charges_mm
        self._xyz_qm = xyz_qm
        self._xyz_mm = xyz_mm

        # Batch the inputs if necessary.
        if self._atomic_numbers.ndim == 1:
            self._atomic_numbers = self._atomic_numbers.unsqueeze(0)
            self._charges_mm = self._charges_mm.unsqueeze(0)
            self._xyz_qm = self._xyz_qm.unsqueeze(0)
            self._xyz_mm = self._xyz_mm.unsqueeze(0)

        batch_size = self._atomic_numbers.shape[0]

        # Check and store the Lennard-Jones parameters of the MM atoms.
        if self._lj is not None:
            if sigma_mm is None or epsilon_mm is None:
                raise ValueError(
                    "'sigma_mm' and 'epsilon_mm' are required when "
                    "'dispersion_mode' is 'lj'"
                )
            if external_params is not None:
                raise ValueError(
                    "'external_params' cannot be used when 'dispersion_mode' is 'lj'"
                )
            if sigma_mm.ndim == 1:
                sigma_mm = sigma_mm.unsqueeze(0)
            if epsilon_mm.ndim == 1:
                epsilon_mm = epsilon_mm.unsqueeze(0)
            if (
                sigma_mm.shape != self._charges_mm.shape
                or epsilon_mm.shape != self._charges_mm.shape
            ):
                raise ValueError(
                    "'sigma_mm' and 'epsilon_mm' must have the same shape as "
                    "'charges_mm'"
                )
            self._sigma_mm = sigma_mm
            self._epsilon_mm = epsilon_mm
        elif sigma_mm is not None or epsilon_mm is not None:
            raise ValueError(
                "'sigma_mm' and 'epsilon_mm' require 'dispersion_mode' to be 'lj'"
            )

        # Ensure cell is a tensor and expand it to the batch size.
        if cell is not None:
            if isinstance(cell, _torch.Tensor):
                cell = cell.to(dtype=self._xyz_qm.dtype, device=self._xyz_qm.device)
                if cell.ndim == 2:
                    cell = cell.unsqueeze(0)
                cell = cell.expand(batch_size, 3, 3)
            else:
                raise TypeError("'cell' must be of type 'torch.Tensor'")

        # Pre-process the coordinates and apply the switching function.
        self._xyz_qm, self._xyz_mm, self._charges_mm = _apply_cutoff(
            self._atomic_numbers,
            self._charges_mm,
            self._xyz_qm,
            self._xyz_mm,
            cell,
            self._cutoff,
            self._switch_width,
            preprocess,
            use_switching_function,
        )
        if preprocess:
            self._check_box(self._atomic_numbers, self._xyz_qm, cell)

        # Ensure qm_charge is a tensor and repeat for batch size if necessary
        if isinstance(qm_charge, int):
            qm_charge = _torch.full(
                (batch_size,),
                qm_charge if qm_charge != 0 else self._qm_charge,
                dtype=_torch.int64,
                device=self._device,
            )
        elif isinstance(qm_charge, _torch.Tensor):
            if qm_charge.ndim == 0:
                qm_charge = qm_charge.repeat(batch_size).to(self._device)
            elif qm_charge.shape[0] != batch_size:
                raise ValueError("'qm_charge' must have one charge per batch element")

        # If there are no point charges, return zeros. The long-range
        # correction to the Lennard-Jones energy doesn't depend on the MM
        # atoms that are passed, so it is added without them. The energies
        # are then kept connected to the inputs for autograd.
        empty_energy: Optional[Tensor] = None
        if xyz_mm.shape[1] == 0:
            if self._lj is None:
                return _torch.zeros(
                    2, batch_size, dtype=self._xyz_qm.dtype, device=self._xyz_qm.device
                )
            empty_energy = self._xyz_mm.sum(dim=(1, 2)) + self._charges_mm.sum(dim=1)
            empty_energy = empty_energy.to(dtype=self._xyz_qm.dtype)
            empty_energy = empty_energy + self._xyz_qm.sum(dim=(1, 2)) * 0.0
            if cell is None or self._lj._sigma_env.numel() == 0:
                return empty_energy.unsqueeze(0).expand(3, -1)

        ANGSTROM_TO_BOHR = 1.8897261258369282
        # Get the parameters from the base model:
        #    valence widths, core charges, valence charges, A_thole tensor
        # These are returned as batched tensors, so we need to extract the
        # first element of each.
        c6: Optional[Tensor] = None
        sigma_scale: Optional[Tensor] = None
        if external_params is not None:
            s = external_params["s"]
            q_core = external_params["q_core"]
            q_val = external_params["q_val"]
            mu = external_params.get("mu")
            theta = external_params.get("theta")

            xyz_qm_bohr = self._xyz_qm * ANGSTROM_TO_BOHR
            mask = atomic_numbers > 0

            species_id = self._emle_base._species_map[atomic_numbers]
            k = external_params["k_Z"][species_id]

            # Flexible alpha: per-atom correction to the per-species ratio.
            k_alpha = external_params.get("k_alpha")
            if k_alpha is not None:
                k = k * k_alpha

            r_data = self._emle_base._get_r_data(xyz_qm_bohr, mask)
            A_thole = self._emle_base._get_A_thole(
                r_data, s, q_val, k, external_params["a_Thole"]
            )
        else:
            if self._lj is not None and self._method != "mm":
                # Also get the dispersion parameters:
                #    XDM moments, radius scaling factors
                s, q_core, q_val, A_thole, c6, sigma_scale = self._emle_base._forward(
                    self._atomic_numbers,
                    self._xyz_qm,
                    qm_charge,
                    True,
                )
            else:
                s, q_core, q_val, A_thole = self._emle_base(
                    self._atomic_numbers,
                    self._xyz_qm,
                    qm_charge,
                )
            mu = None
            theta = None

        # Convert coordinates to Bohr.
        xyz_qm_bohr = self._xyz_qm * ANGSTROM_TO_BOHR
        xyz_mm_bohr = self._xyz_mm * ANGSTROM_TO_BOHR

        # Use the MM charges of the QM atoms.
        if self._method == "mm":
            q_core = self._q_core_mm.expand(batch_size, -1)
            q_val = _torch.zeros_like(
                q_core, dtype=self._charges_mm.dtype, device=self._device
            )

        # Compute the static and induced energies.
        if empty_energy is not None:
            E_static, E_ind = empty_energy, empty_energy
        else:
            E_static, E_ind = self._electrostatics(
                xyz_qm_bohr,
                xyz_mm_bohr,
                self._charges_mm,
                s,
                q_core,
                q_val,
                A_thole,
                self._atomic_numbers > 0,
                mu,
                theta,
            )

        if self._lj is None:
            return _torch.stack((E_static, E_ind), dim=0)

        # Convert the cell to Bohr for the long-range correction.
        cell_bohr: Optional[Tensor] = None
        if cell is not None:
            cell_bohr = cell * ANGSTROM_TO_BOHR

        # Compute the Lennard-Jones energy.
        E_lj = self._get_lj_energy(
            c6, sigma_scale, A_thole, xyz_qm_bohr, xyz_mm_bohr, cell_bohr
        )

        return _torch.stack((E_static, E_ind, E_lj), dim=0)

    def _get_lj_energy(
        self,
        c6: Optional[Tensor],
        sigma_scale: Optional[Tensor],
        A_thole: Tensor,
        xyz_qm_bohr: Tensor,
        xyz_mm_bohr: Tensor,
        cell: Optional[Tensor],
    ) -> Tensor:
        """
        Internal method, computes the Lennard-Jones energy between the QM and
        MM atoms of the current inputs to the forward method. Only called if
        'dispersion_mode' is "lj".

        Parameters
        ----------

        c6: torch.Tensor (N_BATCH, N_QM_ATOMS)
            The XDM moments predicted by the base model, or None to use the
            MM Lennard-Jones parameters of the QM atoms ('mm' method).

        sigma_scale: torch.Tensor (N_BATCH, N_QM_ATOMS)
            The radius scaling factors predicted by the base model, or None.

        A_thole: torch.Tensor (N_BATCH, N_QM_ATOMS * 3, N_QM_ATOMS * 3)
            The A matrix for induced dipoles prediction.

        xyz_qm_bohr: torch.Tensor (N_BATCH, N_QM_ATOMS, 3)
            Positions of QM atoms in Bohr.

        xyz_mm_bohr: torch.Tensor (N_BATCH, N_MM_ATOMS, 3)
            Positions of MM atoms in Bohr.

        cell: torch.Tensor (N_BATCH, 3, 3)
            The simulation cell vectors in Bohr, or None.

        Returns
        -------

        result: torch.Tensor (N_BATCH,)
            The Lennard-Jones energy in Hartree.
        """
        ANGSTROM_TO_BOHR = 1.8897261258369282
        batch_size = self._atomic_numbers.shape[0]
        mask = self._atomic_numbers > 0
        mm_sigma = self._mm_sigma
        mm_epsilon = self._mm_epsilon

        if c6 is not None and sigma_scale is not None:
            # Derive the Lennard-Jones parameters of the QM atoms from their
            # predicted properties.
            alpha = self._emle_base.get_isotropic_polarizabilities_thole(A_thole, mask)
            C6 = self._lj.get_dispersion_coefficients(c6, alpha)
            C6 = self._lj.fold_polar_h_c6(C6, self._atomic_numbers)
            sigma_qm, epsilon_qm = self._lj.get_parameters(C6, alpha, sigma_scale, mask)
        elif mm_sigma is not None and mm_epsilon is not None:
            # Use the MM Lennard-Jones parameters of the QM atoms.
            sigma_qm = mm_sigma.expand(batch_size, -1) * ANGSTROM_TO_BOHR
            epsilon_qm = mm_epsilon.expand(batch_size, -1)
        else:
            raise ValueError(
                "The Lennard-Jones parameters of the QM atoms are not available"
            )

        return self._lj(
            xyz_qm_bohr,
            xyz_mm_bohr,
            sigma_qm,
            epsilon_qm,
            self._sigma_mm * ANGSTROM_TO_BOHR,
            self._epsilon_mm,
            mask,
            cell,
        )
