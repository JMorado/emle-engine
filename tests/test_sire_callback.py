import numpy
import pytest
import torch

from emle._backends._backend import Backend
from emle.calculator import EMLECalculator

try:
    import aimnet

    has_aimnet = True
except ImportError:
    has_aimnet = False


@pytest.mark.parametrize(
    "backend",
    [
        None,
        pytest.param(
            "aimnet2",
            marks=pytest.mark.skipif(not has_aimnet, reason="aimnet not installed"),
        ),
    ],
)
def test_sire_callback_no_mm_atoms(backend):
    """
    Make sure that the Sire callback works when there are no MM atoms,
    e.g. a QM region in the gas phase or with no MM atoms within the cutoff.
    """

    kwargs = {"device": "cpu"}
    if backend is not None:
        kwargs["backend"] = backend
    calculator = EMLECalculator(**kwargs)

    # A water molecule, with no MM atoms.
    atomic_numbers = [8, 1, 1]
    xyz_qm = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]

    result = calculator._sire_callback(atomic_numbers, [], xyz_qm, [])

    # There are forces on the QM atoms and none on the MM atoms.
    assert len(result[1]) == 3
    assert result[2] == []


def test_sire_callback_undamped_induced_field():
    """
    Make sure that the calculator passes 'damp_induced_field' to the EMLE
    model, also to that of a Torch base backend, and that the undamped field
    can't be used with the "emle-mace" backend.
    """
    from emle.models import EMLE

    atomic_numbers = numpy.load("tests/input/atomic_numbers.npy")
    charges_mm = numpy.load("tests/input/charges_mm.npy")
    xyz_qm = numpy.load("tests/input/xyz_qm.npy")
    xyz_mm = numpy.load("tests/input/xyz_mm.npy")
    args = [x.tolist() for x in (atomic_numbers, charges_mm, xyz_qm, xyz_mm)]

    results = [
        EMLECalculator(backend=backend, device="cpu", **kwargs)._sire_callback(*args)
        for backend in (None, "torchani")
        for kwargs in ({}, {"damp_induced_field": False})
    ]

    # The energy in kJ/mol changes by the difference of the induced energies.
    inputs = (
        torch.tensor(atomic_numbers, dtype=torch.int64),
        torch.tensor(charges_mm, dtype=torch.float32),
        torch.tensor(xyz_qm, dtype=torch.float32),
        torch.tensor(xyz_mm, dtype=torch.float32),
    )
    device = torch.device("cpu")
    E_damped = EMLE(device=device)(*inputs)
    E_undamped = EMLE(device=device, damp_induced_field=False)(*inputs)
    delta = (E_undamped[1] - E_damped[1]).item() * HARTREE_TO_KJ_MOL
    assert abs(delta) > 0.1
    assert results[1][0] - results[0][0] == pytest.approx(delta, abs=5e-3)
    # The total energy with the backend includes the in vacuo energy, which is
    # large compared with the resolution of single precision.
    assert results[3][0] - results[2][0] == pytest.approx(delta, abs=0.1)

    with pytest.raises(ValueError, match="'emle-mace' backend"):
        EMLECalculator(backend="emle-mace", device="cpu", damp_induced_field=False)


@pytest.mark.parametrize("lambda_value", [None, 0.5])
def test_sire_callback_no_mm_atoms_after_mm_atoms(lambda_value):
    """
    An empty selection works without a backend, on the first call and after
    a nonempty call.
    """

    options = {}
    if lambda_value is not None:
        options = {
            "lambda_interpolate": lambda_value,
            "parm7": "tests/input/adp_qm.parm7",
            "qm_indices": [0, 1, 2],
            "mm_charges": [-0.8, 0.4, 0.4],
        }
    calculator = EMLECalculator(backend=None, device="cpu", **options)

    # A water molecule.
    atomic_numbers = [8, 1, 1]
    xyz_qm = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]

    # Two MM charges.
    charges_mm = [-0.8, 0.4]
    xyz_mm = [[4.0, 1.0, 1.0], [4.5, 1.8, 1.0]]

    empty = calculator._sire_callback(atomic_numbers, [], xyz_qm, [])
    assert empty == (0.0, [[0.0, 0.0, 0.0]] * 3, [])

    result = calculator._sire_callback(atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    assert result[0] != 0.0
    assert len(result[2]) == 2

    padded = calculator._sire_callback(
        atomic_numbers, charges_mm[:1], xyz_qm, xyz_mm[:1]
    )
    assert all(numpy.isfinite(component).all() for component in padded)

    assert calculator._sire_callback(atomic_numbers, [], xyz_qm, []) == empty


# Conversion factors that are independent of those used by the calculator.
HARTREE_TO_KJ_MOL = 2625.4996395
BOHR_TO_ANGSTROM = 0.529177210903

# The cell and the Lennard-Jones cutoff and switching distance in Angstrom.
LJ_CELL = [[40.0, 0.0, 0.0], [0.0, 40.0, 0.0], [0.0, 0.0, 40.0]]
LJ_CUTOFF = 10.0
LJ_SWITCH_DISTANCE = 9.0


def _lj_system():
    """
    The test system as part of a larger system with Lennard-Jones parameters
    for all atoms, in Angstrom and kJ/mol. The QM atoms are spread over the
    system, the MM atoms are passed in a different order and not all of them
    are passed. The last MM charge is a virtual charge, i.e. has no index.
    """
    atomic_numbers = numpy.load("tests/input/atomic_numbers.npy")
    charges_mm = numpy.load("tests/input/charges_mm.npy")
    xyz_qm = numpy.load("tests/input/xyz_qm.npy")
    xyz_mm = numpy.load("tests/input/xyz_mm.npy")

    num_qm = len(atomic_numbers)
    num_mm = len(charges_mm)
    num_atoms = num_qm + num_mm + 15

    rng = numpy.random.default_rng(42)
    lj_sigma = rng.uniform(2.5, 3.5, num_atoms)
    lj_epsilon = rng.uniform(0.1, 0.8, num_atoms)
    # Some atoms have no Lennard-Jones interaction.
    lj_epsilon[rng.choice(num_atoms, num_atoms // 4, replace=False)] = 0.0

    qm_indices = rng.permutation(num_atoms)[:num_qm].tolist()
    others = numpy.setdiff1d(numpy.arange(num_atoms), qm_indices)
    idx_mm = rng.permutation(others)[: num_mm - 1]

    return (
        atomic_numbers,
        charges_mm,
        xyz_qm,
        xyz_mm,
        lj_sigma,
        lj_epsilon,
        qm_indices,
        idx_mm,
    )


def _lj_kwargs(model, lj_sigma, lj_epsilon, qm_indices):
    """
    The options of a calculator with Lennard-Jones embedding.
    """
    return {
        "model": model,
        "backend": None,
        "device": "cpu",
        "qm_indices": qm_indices,
        "dispersion_mode": "lj",
        "lj_sigma": lj_sigma,
        "lj_epsilon": lj_epsilon,
        "lj_cutoff": LJ_CUTOFF,
        "lj_switch_distance": LJ_SWITCH_DISTANCE,
    }


def _lj_models(model, lj_sigma, lj_epsilon, qm_indices, mm_charges=None):
    """
    Create the EMLE model that the calculator is expected to use, and the one
    for the MM end state if 'mm_charges' are passed.
    """
    from emle.models import EMLE

    lj_epsilon = lj_epsilon / HARTREE_TO_KJ_MOL
    is_mm = numpy.ones(len(lj_sigma), dtype=bool)
    is_mm[qm_indices] = False

    kwargs = {
        "model": model,
        "dispersion_mode": "lj",
        "lj_cutoff": LJ_CUTOFF,
        "lj_switch_distance": LJ_SWITCH_DISTANCE,
        "lj_correction_sigma": lj_sigma[is_mm],
        "lj_correction_epsilon": lj_epsilon[is_mm],
        "device": torch.device("cpu"),
    }

    emle = EMLE(**kwargs)
    if mm_charges is None:
        return emle

    emle_mm = EMLE(
        method="mm",
        mm_charges=mm_charges,
        mm_sigma=lj_sigma[qm_indices],
        mm_epsilon=lj_epsilon[qm_indices],
        **kwargs,
    )
    return emle, emle_mm


def _lj_reference(
    model, atomic_numbers, charges_mm, xyz_qm, xyz_mm, sigma_mm=None, epsilon_mm=None
):
    """
    Evaluate an EMLE model directly, in single precision. Returns the energy
    components in Hartree and the gradients with respect to the QM and MM
    positions in Hartree/Angstrom.
    """
    atomic_numbers = torch.tensor(atomic_numbers, dtype=torch.int64)
    charges_mm = torch.tensor(charges_mm, dtype=torch.float32)
    xyz_qm = torch.tensor(xyz_qm, dtype=torch.float32, requires_grad=True)
    xyz_mm = torch.tensor(xyz_mm, dtype=torch.float32, requires_grad=True)
    cell = torch.tensor(LJ_CELL, dtype=torch.float32)
    kwargs = {}
    if sigma_mm is not None:
        kwargs["sigma_mm"] = torch.tensor(sigma_mm, dtype=torch.float32)
        kwargs["epsilon_mm"] = torch.tensor(epsilon_mm, dtype=torch.float32)

    E = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm, cell, **kwargs)
    grad_qm, grad_mm = torch.autograd.grad(E.sum(), (xyz_qm, xyz_mm))

    return E.detach().numpy(), grad_qm.numpy(), grad_mm.numpy()


def _lj_mm_parameters(lj_sigma, lj_epsilon, idx_mm, num_mm):
    """
    Gather the Lennard-Jones parameters of the MM atoms passed to the
    calculator, in Angstrom and Hartree. Charges without an index have none.
    """
    sigma_mm = numpy.zeros(num_mm)
    epsilon_mm = numpy.zeros(num_mm)
    sigma_mm[: len(idx_mm)] = lj_sigma[idx_mm]
    epsilon_mm[: len(idx_mm)] = lj_epsilon[idx_mm] / HARTREE_TO_KJ_MOL
    return sigma_mm, epsilon_mm


def test_sire_callback_lj(dispersion_model):
    """
    Make sure that the Sire callback adds the Lennard-Jones energy and forces,
    using the indices of the MM atoms to look up their parameters, when the
    number of MM atoms changes between calls and with a virtual charge.
    """
    dispersion_model = dispersion_model[0]
    atomic_numbers, charges_mm, xyz_qm, xyz_mm, *lj = _lj_system()
    lj_sigma, lj_epsilon, qm_indices, idx_mm = lj

    kwargs = _lj_kwargs(dispersion_model, lj_sigma, lj_epsilon.tolist(), qm_indices)
    calculator = EMLECalculator(**kwargs)
    reference_model = _lj_models(dispersion_model, lj_sigma, lj_epsilon, qm_indices)

    # The number of MM atoms grows and then shrinks, so that the inputs of the
    # last call are padded. The last charge never has an index.
    energies = []
    for num_mm in (100, len(charges_mm), 100):
        q = charges_mm[:num_mm]
        xyz = xyz_mm[:num_mm]
        idx = idx_mm[: num_mm - 1]

        result = calculator._sire_callback(
            atomic_numbers.tolist(),
            q.tolist(),
            xyz_qm.tolist(),
            xyz.tolist(),
            LJ_CELL,
            idx.tolist(),
        )
        assert len(result) == 4
        assert numpy.array(result[3]).shape == (num_mm,)

        sigma_mm, epsilon_mm = _lj_mm_parameters(lj_sigma, lj_epsilon, idx, num_mm)
        E, grad_qm, grad_mm = _lj_reference(
            reference_model, atomic_numbers, q, xyz_qm, xyz, sigma_mm, epsilon_mm
        )
        assert abs(E[2].item() * HARTREE_TO_KJ_MOL) > 1.0

        # Convert to kJ/mol and kJ/mol/nm. The static energy changes by about
        # 1e-3 kJ/mol when the inputs are padded, since it is evaluated in
        # single precision.
        assert result[0] == pytest.approx(E.sum() * HARTREE_TO_KJ_MOL, abs=5e-3)
        force_qm = -grad_qm * HARTREE_TO_KJ_MOL * 10.0
        force_mm = -grad_mm * HARTREE_TO_KJ_MOL * 10.0
        assert numpy.allclose(result[1], force_qm, rtol=1e-5, atol=1e-2)
        assert numpy.allclose(result[2], force_mm, rtol=1e-5, atol=1e-2)
        energies.append(result[0])

    # The long-range correction survives an empty local MM selection.
    result = calculator._sire_callback(
        atomic_numbers.tolist(), [], xyz_qm.tolist(), [], LJ_CELL, []
    )
    tail, _, _ = _lj_reference(
        reference_model, atomic_numbers, charges_mm[:0], xyz_qm, xyz_mm[:0], [], []
    )
    assert tail[2, 0] < 0.0
    assert result[0] == pytest.approx(tail.sum() * HARTREE_TO_KJ_MOL)
    assert numpy.isfinite(result[1]).all() and numpy.any(result[1])
    assert result[2] == []

    # The long-range correction can be disabled.
    calculator = EMLECalculator(**kwargs, lj_long_range_correction=False)
    result = calculator._sire_callback(
        atomic_numbers.tolist(),
        charges_mm.tolist(),
        xyz_qm.tolist(),
        xyz_mm.tolist(),
        LJ_CELL,
        idx_mm.tolist(),
    )
    E_tail = tail[2, 0] * HARTREE_TO_KJ_MOL
    assert result[0] == pytest.approx(energies[1] - E_tail, abs=5e-3)


def test_sire_callback_lj_polar_h_bonds(dispersion_model, tmp_path):
    """
    Make sure that the bonds of the QM region, which are used to find the
    polar hydrogens, are required and can be set through the calculator.
    """
    import scipy.io

    atomic_numbers, charges_mm, xyz_qm, xyz_mm, *lj = _lj_system()
    lj_sigma, lj_epsilon, qm_indices, idx_mm = lj

    # A model that moves part of the dispersion coefficients of the polar
    # hydrogens to the atoms they are bonded to.
    params = scipy.io.loadmat(dispersion_model[0], squeeze_me=True)
    params = {k: v for k, v in params.items() if not k.startswith("__")}
    params["polar_h_fold"] = 0.04
    model = str(tmp_path / "fold.mat")
    scipy.io.savemat(model, params)

    # One of the two N-H bonds of the molecule, in QM-local order.
    bonds = [(6, 7)]
    assert atomic_numbers[6] == 7 and atomic_numbers[7] == 1

    kwargs = _lj_kwargs(model, lj_sigma, lj_epsilon, qm_indices)
    args = (
        atomic_numbers.tolist(),
        charges_mm.tolist(),
        xyz_qm.tolist(),
        xyz_mm.tolist(),
        LJ_CELL,
        idx_mm.tolist(),
    )

    calculator = EMLECalculator(**kwargs)
    with pytest.raises(Exception, match="requires the QM bonds"):
        calculator._sire_callback(*args)
    calculator.set_polar_h_bonds(bonds)
    result = calculator._sire_callback(*args)

    reference_model = _lj_models(model, lj_sigma, lj_epsilon, qm_indices)
    reference_model.set_polar_h_bonds(bonds)
    sigma_mm, epsilon_mm = _lj_mm_parameters(
        lj_sigma, lj_epsilon, idx_mm, len(charges_mm)
    )
    E, _, _ = _lj_reference(
        reference_model,
        atomic_numbers,
        charges_mm,
        xyz_qm,
        xyz_mm,
        sigma_mm,
        epsilon_mm,
    )
    assert result[0] == pytest.approx(E.sum() * HARTREE_TO_KJ_MOL, abs=5e-3)
    calculator.set_polar_h_bonds([])
    assert abs(calculator._sire_callback(*args)[0] - result[0]) > 0.1


@pytest.mark.parametrize("lambda_interpolate", [0.0, 0.5])
def test_interpolate_lj(lambda_interpolate, dispersion_model):
    """
    Make sure that the interpolated energy and gradients are the lambda
    weighted mean of those of the MM and EMLE models with Lennard-Jones
    embedding, where the MM end state uses the MM parameters of the QM region.
    """
    dispersion_model = dispersion_model[0]
    atomic_numbers, charges_mm, xyz_qm, xyz_mm, *lj = _lj_system()
    lj_sigma, lj_epsilon, qm_indices, idx_mm = lj

    rng = numpy.random.default_rng(42)
    mm_charges = rng.uniform(-0.5, 0.5, len(atomic_numbers))

    calculator = EMLECalculator(
        parm7="tests/input/adp.parm7",
        mm_charges=mm_charges,
        lambda_interpolate=lambda_interpolate,
        **_lj_kwargs(dispersion_model, lj_sigma, lj_epsilon, qm_indices),
    )
    emle, emle_mm = _lj_models(
        dispersion_model, lj_sigma, lj_epsilon, qm_indices, mm_charges
    )
    sigma_mm, epsilon_mm = _lj_mm_parameters(
        lj_sigma, lj_epsilon, idx_mm, len(charges_mm)
    )

    result = calculator._calculate_energy_and_gradients(
        atomic_numbers,
        charges_mm,
        xyz_qm,
        xyz_mm,
        cell=numpy.array(LJ_CELL),
        idx_mm=idx_mm,
    )
    assert len(result) == 9
    _, _, E_tot, grad_qm, grad_mm, lam, E_mm, E_emle, _ = result
    assert lam == lambda_interpolate

    # The end states, with gradients in Hartree/Bohr.
    args = (atomic_numbers, charges_mm, xyz_qm, xyz_mm, sigma_mm, epsilon_mm)
    E_1, grad_qm_1, grad_mm_1 = _lj_reference(emle, *args)
    E_0, grad_qm_0, grad_mm_0 = _lj_reference(emle_mm, *args)
    assert abs(E_1[2] - E_0[2]) > 1e-3
    assert E_emle == pytest.approx(E_1.sum(), rel=1e-5)
    assert E_mm == pytest.approx(E_0.sum(), rel=1e-5)

    # The lambda weighted mean.
    w = lambda_interpolate
    assert E_tot == pytest.approx(w * E_1.sum() + (1 - w) * E_0.sum(), rel=1e-5)
    for grad, grad_1, grad_0 in [
        (grad_qm, grad_qm_1, grad_qm_0),
        (grad_mm, grad_mm_1, grad_mm_0),
    ]:
        grad_ref = (w * grad_1 + (1 - w) * grad_0) * BOHR_TO_ANGSTROM
        assert numpy.allclose(grad, grad_ref, rtol=1e-5, atol=1e-6)


class _HarmonicBackend(Backend):
    """
    A backend that needs no external software: a harmonic restraint of each
    atom to the origin.
    """

    def calculate(self, atomic_numbers, xyz, forces=True):
        if xyz.ndim == 2:
            xyz = xyz[None]
        energy = 1e-4 * (xyz**2).sum(axis=(1, 2))
        return energy, -2e-4 * xyz * BOHR_TO_ANGSTROM


def test_lj_backends(dispersion_model, monkeypatch):
    """
    Make sure that Lennard-Jones embedding can be used with a backend that
    isn't a Torch model, and that the settings of the calculator are those
    without Lennard-Jones embedding.
    """
    import emle._backends

    # Use the harmonic backend in place of XTB, which might not be installed.
    monkeypatch.setattr(emle._backends, "XTB", _HarmonicBackend)

    atomic_numbers, charges_mm, xyz_qm, xyz_mm, *lj = _lj_system()
    lj_sigma, lj_epsilon, qm_indices, idx_mm = lj
    kwargs = _lj_kwargs(dispersion_model[0], lj_sigma, lj_epsilon, qm_indices)
    args = (
        atomic_numbers.tolist(),
        charges_mm.tolist(),
        xyz_qm.tolist(),
        xyz_mm.tolist(),
        LJ_CELL,
        idx_mm.tolist(),
    )

    # The embedding energy and forces, and the in vacuo energy and forces of
    # the backend in kJ/mol and kJ/mol/nm.
    reference = EMLECalculator(**kwargs)._sire_callback(*args)
    energy_vac = 1e-4 * (xyz_qm**2).sum() * HARTREE_TO_KJ_MOL
    force_vac = -2e-4 * xyz_qm * HARTREE_TO_KJ_MOL * 10.0

    calculator = EMLECalculator(**{**kwargs, "backend": "xtb"})
    result = calculator._sire_callback(*args)
    assert len(result) == 4
    assert result[0] == pytest.approx(reference[0] + energy_vac, rel=1e-5)
    assert numpy.allclose(
        result[1], numpy.array(reference[1]) + force_vac, rtol=1e-5, atol=1e-2
    )
    assert numpy.allclose(result[2], reference[2], rtol=1e-5, atol=1e-2)

    # The settings have no Lennard-Jones options.
    settings = EMLECalculator(
        backend="xtb", model=dispersion_model[0], device="cpu"
    )._settings
    assert calculator._settings == {**settings, "qm_indices": qm_indices}


@pytest.mark.parametrize("backend", ["torchani", "mace"])
def test_lj_torch_backend(backend, dispersion_model, tmp_path):
    """
    Make sure that a Torch base backend, which computes the embedding energy
    itself, adds the same Lennard-Jones energy, with polar hydrogen
    redistribution, as the calculator without a backend.
    """
    import scipy.io

    if backend == "mace":
        pytest.importorskip("mace")

    atomic_numbers, charges_mm, xyz_qm, xyz_mm, *lj = _lj_system()
    lj_sigma, lj_epsilon, qm_indices, idx_mm = lj

    params = scipy.io.loadmat(dispersion_model[0], squeeze_me=True)
    params = {k: v for k, v in params.items() if not k.startswith("__")}
    params["polar_h_fold"] = 0.04
    model = str(tmp_path / "fold.mat")
    scipy.io.savemat(model, params)

    args = (
        atomic_numbers.tolist(),
        charges_mm.tolist(),
        xyz_qm.tolist(),
        xyz_mm.tolist(),
        LJ_CELL,
        idx_mm.tolist(),
    )
    lj_kwargs = _lj_kwargs(model, lj_sigma, lj_epsilon, qm_indices)
    no_lj_kwargs = {"model": model, "device": "cpu", "qm_indices": qm_indices}

    results = {}
    for name, kwargs in (("lj", lj_kwargs), ("no_lj", no_lj_kwargs)):
        for b in (None, backend):
            calculator = EMLECalculator(**{**kwargs, "backend": b})
            if name == "lj":
                calculator.set_polar_h_bonds([(6, 7)])
            results[name, b] = calculator._sire_callback(*args)

    # The backend adds the same in vacuo energy and forces with and without
    # Lennard-Jones embedding.
    for i in range(3):
        with_lj = numpy.array(results["lj", backend][i]) - results["lj", None][i]
        without_lj = (
            numpy.array(results["no_lj", backend][i]) - results["no_lj", None][i]
        )
        assert numpy.allclose(with_lj, without_lj, rtol=1e-4, atol=1e-2)


def test_lj_errors(dispersion_model):
    """
    Make sure that invalid Lennard-Jones options are caught.
    """
    atomic_numbers, charges_mm, xyz_qm, xyz_mm, *lj = _lj_system()
    lj_sigma, lj_epsilon, qm_indices, idx_mm = lj
    kwargs = _lj_kwargs(dispersion_model[0], lj_sigma, lj_epsilon, qm_indices)

    # Required options.
    for name in ("qm_indices", "lj_sigma", "lj_epsilon", "lj_cutoff"):
        with pytest.raises(ValueError, match=f"'{name}'.* must be specified"):
            EMLECalculator(**{**kwargs, name: None})

    # Options that need Lennard-Jones embedding.
    with pytest.raises(ValueError, match="'lj_cutoff' requires 'dispersion_mode'"):
        EMLECalculator(backend=None, device="cpu", lj_cutoff=LJ_CUTOFF)

    # The joint EMLE-MACE model has no Lennard-Jones embedding.
    with pytest.raises(ValueError, match="'emle-mace' backend"):
        EMLECalculator(**{**kwargs, "backend": "emle-mace"})

    # Invalid parameters and indices of the QM region.
    with pytest.raises(ValueError, match="must have the same length"):
        EMLECalculator(**{**kwargs, "lj_sigma": lj_sigma[:-1]})
    with pytest.raises(ValueError, match="'qm_indices' are out of range"):
        EMLECalculator(**{**kwargs, "qm_indices": [len(lj_sigma)]})

    # There must be one MM charge for each atom of the QM region.
    mm_charges = numpy.zeros(len(qm_indices) - 1)
    with pytest.raises(ValueError, match="must match the number of 'mm_charges'"):
        EMLECalculator(**kwargs, method="mm", mm_charges=mm_charges)

    # The indices of the MM atoms are required, so only the Sire callback
    # can be used, and link atoms aren't supported.
    calculator = EMLECalculator(**kwargs)
    with pytest.raises(RuntimeError, match="indices of the MM atoms are required"):
        calculator._calculate_energy_and_gradients(
            atomic_numbers, charges_mm, xyz_qm, xyz_mm
        )
    with pytest.raises(RuntimeError, match="Link atoms aren't supported"):
        calculator._calculate_energy_and_gradients(
            numpy.append(atomic_numbers, 1),
            charges_mm,
            numpy.append(xyz_qm, [[0.0, 0.0, 0.0]], axis=0),
            xyz_mm,
            idx_mm=idx_mm,
        )
    with pytest.raises(RuntimeError, match="contain atoms of the QM region"):
        calculator._calculate_energy_and_gradients(
            atomic_numbers, charges_mm[:1], xyz_qm, xyz_mm[:1], idx_mm=qm_indices[:1]
        )
