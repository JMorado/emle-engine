import io
import os

import numpy
import pytest
import torch
from emle.models import *

dtype = torch.float32
device = torch.get_default_device()


@pytest.fixture(scope="module")
def atomic_numbers():
    return torch.tensor(
        numpy.load("tests/input/atomic_numbers.npy"),
        dtype=torch.int64,
        device=device,
    )


@pytest.fixture(scope="module")
def charges_mm():
    return torch.tensor(
        numpy.load("tests/input/charges_mm.npy"),
        dtype=dtype,
        device=device,
    )


@pytest.fixture(scope="module")
def xyz_qm():
    return torch.tensor(
        numpy.load("tests/input/xyz_qm.npy"),
        dtype=dtype,
        device=device,
        requires_grad=True,
    )


@pytest.fixture(scope="module")
def xyz_mm():
    return torch.tensor(
        numpy.load("tests/input/xyz_mm.npy"),
        dtype=dtype,
        device=device,
        requires_grad=True,
    )


try:
    from mace.calculators.foundations_models import mace_off as _mace_off

    has_mace = True
except:
    has_mace = False

try:
    from e3nn.util import jit as _e3nn_jit

    has_e3nn = True
except:
    has_e3nn = False

try:
    import sire as _sire

    has_sire = True
except:
    has_sire = False

try:
    import emle_mace

    has_emle_mace = True
except:
    has_emle_mace = False

MACE_EMLE_MODEL = "tests/input/mace-emle.model"
has_emle_mace_model = os.path.exists(MACE_EMLE_MODEL)

try:
    import deepmd

    has_deepmd = True
except:
    has_deepmd = False


def _build_tiny_deepmd_model(seed, type_map=("H", "C", "N", "O")):
    """
    Build a tiny untrained DeePMD-kit v3 PyTorch energy model and return its
    scripted ScriptModule. Used by the on-the-fly fixtures below — never run
    on real data; the goal is exercising the API contract DeePMDEMLE relies on.
    """
    from deepmd.pt.model.model import get_standard_model

    config = {
        "type_map": list(type_map),
        "descriptor": {
            "type": "se_e2_a",
            "rcut_smth": 0.5,
            "rcut": 5.0,
            "sel": [10] * len(type_map),
            "neuron": [4, 8],
            "axis_neuron": 4,
            "resnet_dt": False,
            "type_one_side": False,
            "seed": seed,
        },
        "fitting_net": {
            "neuron": [8],
            "resnet_dt": True,
            "seed": seed,
        },
    }
    m = get_standard_model(config)
    m.eval()
    return torch.jit.script(m)


@pytest.fixture(scope="session")
def deepmd_model_path(tmp_path_factory):
    if not has_deepmd:
        pytest.skip("deepmd-kit not installed")
    p = tmp_path_factory.mktemp("dp1") / "tiny.pth"
    torch.jit.save(_build_tiny_deepmd_model(seed=1), str(p))
    return str(p)


@pytest.fixture(scope="session")
def deepmd_model_path_2(tmp_path_factory):
    if not has_deepmd:
        pytest.skip("deepmd-kit not installed")
    p = tmp_path_factory.mktemp("dp2") / "tiny.pth"
    torch.jit.save(_build_tiny_deepmd_model(seed=2), str(p))
    return str(p)


@pytest.fixture(scope="session")
def deepmd_model_path_partial_typemap(tmp_path_factory):
    if not has_deepmd:
        pytest.skip("deepmd-kit not installed")
    p = tmp_path_factory.mktemp("dp_partial") / "tiny.pth"
    torch.jit.save(_build_tiny_deepmd_model(seed=3, type_map=("H", "C")), str(p))
    return str(p)


# Reference values computed with float64 to serve as a regression baseline
# for the EMLE single-point energy and gradients.
_EMLE_REFERENCE = {
    "fixed": {
        "energy": [-0.04694829706768215, -0.008400531962381722],
        "grad_qm_0": [0.003351301543246329, 0.0018965630117571137, -0.0041146694189497],
        "grad_mm_0": [
            0.0004374908586717941,
            -0.0009871188091785251,
            -0.0005122610976422208,
        ],
    },
    "flexible": {
        "energy": [-0.04694829706768215, -0.008116915512224699],
        "grad_qm_0": [
            0.0028342878810772108,
            0.002356408404009194,
            -0.004817227101772402,
        ],
        "grad_mm_0": [
            0.00043195332106246736,
            -0.0009844321656743244,
            -0.0004930087933985936,
        ],
    },
}


@pytest.mark.parametrize("alpha_mode", ["fixed", "flexible"])
def test_emle_single_point(alpha_mode):
    """
    Regression test: checks that the EMLE model produces the expected
    single-point energies and gradients (float64, CPU) to guard against
    regressions when optimising the model internals.
    """
    ref = _EMLE_REFERENCE[alpha_mode]
    tol = 1e-8

    _dtype = torch.float64
    _device = torch.device("cpu")

    atomic_numbers = torch.tensor(
        numpy.load("tests/input/atomic_numbers.npy"),
        dtype=torch.int64,
        device=_device,
    )
    charges_mm = torch.tensor(
        numpy.load("tests/input/charges_mm.npy"),
        dtype=_dtype,
        device=_device,
    )
    xyz_qm = torch.tensor(
        numpy.load("tests/input/xyz_qm.npy"),
        dtype=_dtype,
        device=_device,
        requires_grad=True,
    )
    xyz_mm = torch.tensor(
        numpy.load("tests/input/xyz_mm.npy"),
        dtype=_dtype,
        device=_device,
        requires_grad=True,
    )

    model = EMLE(alpha_mode=alpha_mode, dtype=_dtype, device=_device)
    energy = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    grad_qm, grad_mm = torch.autograd.grad(energy.sum(), (xyz_qm, xyz_mm))

    assert energy.shape == (2, 1)
    for i, expected in enumerate(ref["energy"]):
        assert (
            abs(energy[i, 0].item() - expected) < tol
        ), f"energy[{i}] mismatch: got {energy[i,0].item()}, expected {expected}"

    for j, expected in enumerate(ref["grad_qm_0"]):
        assert (
            abs(grad_qm[0, j].item() - expected) < tol
        ), f"grad_qm[0,{j}] mismatch: got {grad_qm[0,j].item()}, expected {expected}"

    for j, expected in enumerate(ref["grad_mm_0"]):
        assert (
            abs(grad_mm[0, j].item() - expected) < tol
        ), f"grad_mm[0,{j}] mismatch: got {grad_mm[0,j].item()}, expected {expected}"


@pytest.mark.parametrize("alpha_mode", ["fixed", "flexible"])
def test_emle(alpha_mode, atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that we can instantiate the default EMLE model, convert
    to TorchScript, then compute energies and gradients.
    """
    # Instantiate the default EMLE model.
    model = EMLE(alpha_mode=alpha_mode)

    # Make sure the model can be converted to TorchScript.
    model = torch.jit.script(model)

    # Get the energy and gradients.
    energy = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    grad_qm, grad_mm = torch.autograd.grad(energy.sum(), (xyz_qm, xyz_mm))

    # Test batched inputs.
    energy = model(
        atomic_numbers.unsqueeze(0).repeat(2, 1),
        charges_mm.unsqueeze(0).repeat(2, 1),
        xyz_qm.unsqueeze(0).repeat(2, 1, 1),
        xyz_mm.unsqueeze(0).repeat(2, 1, 1),
    )


@pytest.mark.parametrize("alpha_mode", ["fixed", "flexible"])
def test_emle_gradients_finite_difference(alpha_mode):
    """
    Check the EMLE energy gradients against central finite differences for a
    QM region with more than 25 atoms, where torch.cdist switches to its
    matrix-multiplication algorithm and no longer returns exactly zero
    self-distances.
    """
    z = numpy.load("tests/input/atomic_numbers.npy")
    xyz = numpy.load("tests/input/xyz_qm.npy")

    # Two copies of the molecule, 6 Angstrom apart.
    atomic_numbers = torch.tensor(numpy.concatenate([z, z]), dtype=torch.int64)
    xyz_qm = torch.tensor(
        numpy.concatenate([xyz, xyz + [6.0, 0.0, 0.0]]), dtype=torch.float64
    )
    xyz_mm = torch.tensor(numpy.load("tests/input/xyz_mm.npy"), dtype=torch.float64)
    charges_mm = torch.tensor(
        numpy.load("tests/input/charges_mm.npy"), dtype=torch.float64
    )

    model = EMLE(alpha_mode=alpha_mode, device=torch.device("cpu"), dtype=torch.float64)

    def energy(xyz_qm, xyz_mm):
        return model(atomic_numbers, charges_mm, xyz_qm, xyz_mm).sum()

    xyz_qm.requires_grad_(True)
    xyz_mm.requires_grad_(True)
    grad_qm, grad_mm = torch.autograd.grad(energy(xyz_qm, xyz_mm), (xyz_qm, xyz_mm))
    xyz_qm = xyz_qm.detach()
    xyz_mm = xyz_mm.detach()

    h = 1e-5
    # Check every QM atom: only a few atoms get non-zero cdist self-distances.
    for i in range(len(atomic_numbers)):
        for k in range(3):
            d = torch.zeros_like(xyz_qm)
            d[i, k] = h
            fd = (energy(xyz_qm + d, xyz_mm) - energy(xyz_qm - d, xyz_mm)) / (2 * h)
            assert torch.isclose(grad_qm[i, k], fd, rtol=1e-5, atol=1e-8)
    for i in (0, 100, 418):
        for k in range(3):
            d = torch.zeros_like(xyz_mm)
            d[i, k] = h
            fd = (energy(xyz_qm, xyz_mm + d) - energy(xyz_qm, xyz_mm - d)) / (2 * h)
            assert torch.isclose(grad_mm[i, k], fd, rtol=1e-5, atol=1e-8)

    # Also check the gradients of the valence charges and the Thole matrix
    # (contracted with fixed random weights), which are more sensitive to
    # spurious gradients on the matrix diagonals than the energy.
    q_total = torch.zeros(1, dtype=torch.int64)
    n = len(atomic_numbers)
    gen = torch.Generator().manual_seed(42)
    w_q = torch.randn(1, n, dtype=torch.float64, generator=gen)
    w_A = torch.randn(1, 3 * n, 3 * n, dtype=torch.float64, generator=gen)

    def base(xyz_qm):
        _, _, q_val, A_thole = model._emle_base(
            atomic_numbers[None], xyz_qm[None], q_total
        )
        return (q_val * w_q).sum() + (A_thole * w_A).sum()

    xyz_qm.requires_grad_(True)
    (grad,) = torch.autograd.grad(base(xyz_qm), xyz_qm)
    xyz_qm = xyz_qm.detach()
    for i in range(n):
        for k in range(3):
            d = torch.zeros_like(xyz_qm)
            d[i, k] = h
            fd = (base(xyz_qm + d) - base(xyz_qm - d)) / (2 * h)
            assert torch.isclose(grad[i, k], fd, rtol=1e-5, atol=1e-6)


def test_emle_pickle(atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that an EMLE model can be pickled and still gives the same energy.
    """
    import pickle

    model = EMLE()
    unpickled = pickle.loads(pickle.dumps(model))

    energy = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    assert torch.allclose(
        energy, unpickled(atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    )


@pytest.mark.parametrize("alpha_mode", ["fixed", "flexible"])
def test_ani2x(alpha_mode, atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that we can instantiate the default ANI2xEMLE model,
    convert to TorchScript, then compute energies and gradients
    """
    # Instantiate the ANI2xEMLE model.
    model = ANI2xEMLE(alpha_mode=alpha_mode)

    # Make sure the model can be converted to TorchScript.
    model = torch.jit.script(model)

    from torchani.models import ANI2x

    # Try using an existing ANI2x model.
    ani2x = ANI2x(periodic_table_index=True)

    # Create a new ANI2xEMLE model with the existing ANI2x model.
    model = ANI2xEMLE(alpha_mode=alpha_mode, ani2x_model=ani2x)

    # Make sure the model can be converted to TorchScript.
    model = torch.jit.script(model)

    # Get the energy and gradients.
    energy = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    grad_qm, grad_mm = torch.autograd.grad(energy.sum(), (xyz_qm, xyz_mm))

    # Test batched inputs.
    energy = model(
        atomic_numbers.unsqueeze(0).repeat(2, 1),
        charges_mm.unsqueeze(0).repeat(2, 1),
        xyz_qm.unsqueeze(0).repeat(2, 1, 1),
        xyz_mm.unsqueeze(0).repeat(2, 1, 1),
    )


@pytest.mark.skipif(not has_mace, reason="mace-torch not installed")
@pytest.mark.skipif(not has_e3nn, reason="e3nn not installed")
@pytest.mark.parametrize("alpha_mode", ["fixed", "flexible"])
@pytest.mark.parametrize(
    "mace_model", ["mace-off23-small", "mace-off23-medium", "mace-off23-large"]
)
def test_mace(alpha_mode, mace_model, atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that we can instantiate MACEMELE models, convert to TorchScript,
    then compute energies and gradients.
    """
    # Instantiate the MACEEMLE model.
    try:
        model = MACEEMLE(alpha_mode=alpha_mode)
    except RuntimeError as e:
        pytest.skip(f"MACE model unavailable: {e}")

    # Make sure the model can be converted to TorchScript.
    model = torch.jit.script(model)

    # Get the energy and gradients.
    energy = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    grad_qm, grad_mm = torch.autograd.grad(energy.sum(), (xyz_qm, xyz_mm))

    # Test batched inputs.
    energy = model(
        atomic_numbers.unsqueeze(0).repeat(2, 1),
        charges_mm.unsqueeze(0).repeat(2, 1),
        xyz_qm.unsqueeze(0).repeat(2, 1, 1),
        xyz_mm.unsqueeze(0).repeat(2, 1, 1),
    )


@pytest.mark.skipif(not has_mace, reason="mace-torch not installed")
@pytest.mark.skipif(not has_e3nn, reason="e3nn not installed")
def test_mace_dtype(atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that MACEEMLE models can be created with a non-default dtype.
    """
    try:
        model = MACEEMLE(dtype=torch.float64)
    except RuntimeError as e:
        pytest.skip(f"MACE model unavailable: {e}")

    energy = model(
        atomic_numbers,
        charges_mm.to(torch.float64),
        xyz_qm.detach().to(torch.float64),
        xyz_mm.detach().to(torch.float64),
    )
    assert energy.dtype == torch.float64


@pytest.mark.skipif(not has_mace, reason="mace-torch not installed")
@pytest.mark.skipif(not has_e3nn, reason="e3nn not installed")
@pytest.mark.parametrize("script", [False, True])
def test_mace_node_attrs(script, atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that the MACE node attributes match MACE's own one-hot encoding, and
    that unsupported elements raise an error.
    """
    from mace.tools import torch_tools, utils

    from emle.models._mace import _get_node_attrs

    try:
        model = MACEEMLE()
    except RuntimeError as e:
        pytest.skip(f"MACE model unavailable: {e}")

    z_table = utils.AtomicNumberTable(model._z_table)
    indices = utils.atomic_numbers_to_indices(atomic_numbers.cpu().numpy(), z_table)
    expected = torch_tools.to_one_hot(
        torch.tensor(indices, dtype=torch.long).unsqueeze(-1), len(z_table)
    )

    func = torch.jit.script(_get_node_attrs) if script else _get_node_attrs
    node_attrs = func(
        atomic_numbers, model._z_to_index, model._num_elements, torch.float32, False
    )
    assert torch.equal(node_attrs.cpu(), expected.to(torch.float32))

    if script:
        model = torch.jit.script(model)

    # Lithium isn't supported by MACE-OFF23.
    unsupported = atomic_numbers.clone()
    unsupported[0] = 3
    with pytest.raises((ValueError, torch.jit.Error), match="does not support"):
        model(unsupported, charges_mm, xyz_qm, xyz_mm)


def _create_mace_model(joint, **kwargs):
    """
    Create a MACEEMLE or MACEEMLEJoint model, skipping the test if the model
    is unavailable.
    """
    if joint:
        if not has_emle_mace:
            pytest.skip("emle-mace not installed")
        if not has_emle_mace_model:
            pytest.skip("Test emle-mace model not found")
        kwargs.pop("dense_aev", None)
        try:
            return MACEEMLEJoint(mace_model=MACE_EMLE_MODEL, **kwargs)
        except RuntimeError as e:
            pytest.skip(f"MACEEMLEJoint model unavailable: {e}")
    try:
        return MACEEMLE(**kwargs)
    except RuntimeError as e:
        pytest.skip(f"MACE model unavailable: {e}")


@pytest.mark.skipif(not has_mace, reason="mace-torch not installed")
@pytest.mark.skipif(not has_e3nn, reason="e3nn not installed")
@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("script", [False, True])
def test_mace_dense_graph(joint, script, atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that passing all pairs of QM atoms to MACE gives the same energies
    and gradients as the neighbour list.
    """
    reference = _create_mace_model(joint, dtype=torch.float64)
    model = _create_mace_model(joint, dense_graph=True, dtype=torch.float64)
    if script:
        model = torch.jit.script(model)

    batch = (
        atomic_numbers.unsqueeze(0).repeat(2, 1),
        charges_mm.to(torch.float64).unsqueeze(0).repeat(2, 1),
        xyz_qm.detach().to(torch.float64).unsqueeze(0).repeat(2, 1, 1),
        xyz_mm.detach().to(torch.float64).unsqueeze(0).repeat(2, 1, 1),
    )

    def run(m):
        z, q, x, y = batch
        x = x.clone().requires_grad_(True)
        y = y.clone().requires_grad_(True)
        energy = m(z, q, x, y)
        return (energy,) + torch.autograd.grad(energy.sum(), (x, y))

    for a, b in zip(run(model), run(reference)):
        assert torch.allclose(a, b, rtol=1e-10, atol=1e-12)


@pytest.mark.skipif(not has_mace, reason="mace-torch not installed")
@pytest.mark.skipif(not has_e3nn, reason="e3nn not installed")
def test_mace_pickle(atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that a MACEEMLE model can be pickled and still gives the same energy.
    """
    import pickle

    try:
        model = MACEEMLE()
    except RuntimeError as e:
        pytest.skip(f"MACE model unavailable: {e}")
    unpickled = pickle.loads(pickle.dumps(model))

    energy = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    assert torch.allclose(
        energy, unpickled(atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    )


# ---------------------------------------------------------------------------
# DeePMDEMLE
#
# Run with float64 because DeePMD-kit's PyTorch backend is built around
# `GLOBAL_PT_FLOAT_PRECISION = float64`; calling `.to(torch.float32)` on the
# loaded model breaks DeePMD's internal type-cast contract (input is upcast
# to float64 but parameters are float32). The DeePMDEMLE composite is
# expected to be used at float64 in practice. The dtype-fix in forward
# (cast E_vac to self._dtype, use self._dtype for empty-MM zeros) is locked
# in by the output-dtype assertions below.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def deepmd_atomic_numbers():
    return torch.tensor(
        numpy.load("tests/input/atomic_numbers.npy"),
        dtype=torch.int64,
        device=torch.device("cpu"),
    )


@pytest.fixture(scope="module")
def deepmd_xyz_qm():
    return torch.tensor(
        numpy.load("tests/input/xyz_qm.npy"),
        dtype=torch.float64,
        device=torch.device("cpu"),
        requires_grad=True,
    )


@pytest.fixture(scope="module")
def deepmd_xyz_mm():
    return torch.tensor(
        numpy.load("tests/input/xyz_mm.npy"),
        dtype=torch.float64,
        device=torch.device("cpu"),
        requires_grad=True,
    )


@pytest.fixture(scope="module")
def deepmd_charges_mm():
    return torch.tensor(
        numpy.load("tests/input/charges_mm.npy"),
        dtype=torch.float64,
        device=torch.device("cpu"),
    )


@pytest.mark.skipif(not has_deepmd, reason="deepmd-kit not installed")
def test_deepmd_scripts_and_runs(
    deepmd_model_path,
    deepmd_atomic_numbers,
    deepmd_charges_mm,
    deepmd_xyz_qm,
    deepmd_xyz_mm,
):
    """
    Mirror of test_mace: the composite must instantiate, script under
    TorchScript, run forward on unbatched and batched inputs, and produce
    an autograd-traceable scalar.
    """
    model = DeePMDEMLE(deepmd_model=deepmd_model_path, dtype=torch.float64)
    model = torch.jit.script(model)

    # The composite always returns (3, num_batches); unbatched input is
    # internally promoted to a batch of 1 (matches MACEEMLE).
    energy = model(
        deepmd_atomic_numbers,
        deepmd_charges_mm,
        deepmd_xyz_qm,
        deepmd_xyz_mm,
    )
    assert energy.shape == (3, 1)
    assert energy.dtype == torch.float64
    grad_qm, grad_mm = torch.autograd.grad(energy.sum(), (deepmd_xyz_qm, deepmd_xyz_mm))
    assert grad_qm.shape == deepmd_xyz_qm.shape
    assert grad_mm.shape == deepmd_xyz_mm.shape

    energy_b = model(
        deepmd_atomic_numbers.unsqueeze(0).repeat(2, 1),
        deepmd_charges_mm.unsqueeze(0).repeat(2, 1),
        deepmd_xyz_qm.unsqueeze(0).repeat(2, 1, 1),
        deepmd_xyz_mm.unsqueeze(0).repeat(2, 1, 1),
    )
    assert energy_b.shape == (3, 2)
    assert energy_b.dtype == torch.float64


@pytest.mark.skipif(not has_deepmd, reason="deepmd-kit not installed")
def test_deepmd_empty_mm(
    deepmd_model_path,
    deepmd_atomic_numbers,
    deepmd_xyz_qm,
):
    """
    The empty-MM branch must return a tensor whose dtype matches the
    composite's _dtype. Catches the original bug where the zeros row was
    built from xyz_qm.dtype, leading to silent dtype promotion in
    torch.stack when xyz_qm.dtype != self._dtype.
    """
    model = DeePMDEMLE(deepmd_model=deepmd_model_path, dtype=torch.float64)
    xyz_mm_empty = torch.zeros(0, 3, dtype=torch.float64)
    charges_mm_empty = torch.zeros(0, dtype=torch.float64)
    energy = model(
        deepmd_atomic_numbers,
        charges_mm_empty,
        deepmd_xyz_qm,
        xyz_mm_empty,
    )
    assert energy.shape == (3, 1)
    assert energy.dtype == model._dtype
    # Static and induced rows must be exactly zero in the no-MM branch.
    assert torch.all(energy[1] == 0)
    assert torch.all(energy[2] == 0)


@pytest.mark.skipif(not has_deepmd, reason="deepmd-kit not installed")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_deepmd_buffer_device(deepmd_model_path):
    """
    Calling .cuda()/.cpu() on the composite must move the registered
    buffers (_z_to_type) — not just the submodules. Before
    the fix the overrides skipped super().to() and the buffers were
    stranded, breaking forward at `self._z_to_type[atomic_numbers]`.
    """
    model = DeePMDEMLE(deepmd_model=deepmd_model_path, dtype=torch.float64)
    assert model._z_to_type.device.type == "cpu"

    model = model.cuda()
    assert model._z_to_type.device.type == "cuda"

    model = model.cpu()
    assert model._z_to_type.device.type == "cpu"


@pytest.mark.skipif(not has_deepmd, reason="deepmd-kit not installed")
def test_deepmd_qbc(
    deepmd_model_path,
    deepmd_model_path_2,
    deepmd_atomic_numbers,
    deepmd_charges_mm,
    deepmd_xyz_qm,
    deepmd_xyz_mm,
):
    """
    Two-model ensemble must populate _E_vac_qbc and _grads_qbc with the
    shapes consumed by EMLECalculator (calculator.py:1351-1352). Different
    seeds must produce non-zero per-model deviations.
    """
    model = DeePMDEMLE(
        deepmd_model=[deepmd_model_path, deepmd_model_path_2],
        dtype=torch.float64,
    )
    energy = model(
        deepmd_atomic_numbers,
        deepmd_charges_mm,
        deepmd_xyz_qm,
        deepmd_xyz_mm,
    )
    assert energy.shape == (3, 1)
    n_qm = deepmd_atomic_numbers.shape[0]
    assert model._E_vac_qbc.shape == (2, 1)
    assert model._grads_qbc.shape == (2, 1, n_qm, 3)
    # Different seeds -> the two members must disagree somewhere.
    assert not torch.allclose(model._E_vac_qbc[0], model._E_vac_qbc[1])
    assert not torch.allclose(model._grads_qbc[0], model._grads_qbc[1])

    # Replicates the calculator's deviation computation
    # (calculator.py:1351-1352) - must produce a finite scalar.
    e_std = torch.std(model._E_vac_qbc).item()
    max_f_std = torch.max(torch.std(model._grads_qbc, dim=0)).item()
    assert numpy.isfinite(e_std)
    assert numpy.isfinite(max_f_std)

    energy_b = model(
        deepmd_atomic_numbers.unsqueeze(0).repeat(2, 1),
        deepmd_charges_mm.unsqueeze(0).repeat(2, 1),
        deepmd_xyz_qm.unsqueeze(0).repeat(2, 1, 1),
        deepmd_xyz_mm.unsqueeze(0).repeat(2, 1, 1),
    )
    assert energy_b.shape == (3, 2)
    assert model._E_vac_qbc.shape == (2, 2)
    assert model._grads_qbc.shape == (2, 2, n_qm, 3)

    torch.jit.script(model)


@pytest.mark.skipif(not has_deepmd, reason="deepmd-kit not installed")
def test_deepmd_type_map_mismatch(deepmd_model_path, deepmd_model_path_partial_typemap):
    """
    Ensemble members must share a type map; otherwise the same atype
    tensor would be silently misinterpreted by the secondaries.
    """
    with pytest.raises(ValueError, match="type_map"):
        DeePMDEMLE(
            deepmd_model=[
                deepmd_model_path,
                deepmd_model_path_partial_typemap,
            ],
            dtype=torch.float64,
        )


@pytest.mark.skipif(not has_mace, reason="mace-torch not installed")
@pytest.mark.skipif(not has_e3nn, reason="e3nn not installed")
@pytest.mark.skipif(not has_emle_mace, reason="emle-mace not installed")
@pytest.mark.skipif(not has_emle_mace_model, reason="Test emle-mace model not found")
def test_emle_mace(atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that we can instantiate MACEEMLEJoint models, convert to TorchScript,
    then compute energies and gradients.
    """
    # Instantiate the MACEEMLEJoint model.
    try:
        model = MACEEMLEJoint(mace_model=MACE_EMLE_MODEL)
    except RuntimeError as e:
        pytest.skip(f"MACEEMLEJoint model unavailable: {e}")

    # Make sure the model can be converted to TorchScript.
    model = torch.jit.script(model)

    # Get the energy and gradients.
    energy = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    grad_qm, grad_mm = torch.autograd.grad(energy.sum(), (xyz_qm, xyz_mm))

    # Test batched inputs.
    energy = model(
        atomic_numbers.unsqueeze(0).repeat(2, 1),
        charges_mm.unsqueeze(0).repeat(2, 1),
        xyz_qm.unsqueeze(0).repeat(2, 1, 1),
        xyz_mm.unsqueeze(0).repeat(2, 1, 1),
    )


def _check_cutoff_options(model, emle, atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that a composite model applies the pre-processing and switching
    function to both its in vacuo and EMLE components.
    """
    box_length = 30.0
    cell = box_length * torch.eye(3, dtype=xyz_qm.dtype, device=xyz_qm.device)

    xyz_qm = xyz_qm.detach()
    xyz_mm = xyz_mm.detach()

    # Split the QM region across the periodic boundary.
    xyz_qm_split = xyz_qm.clone()
    xyz_qm_split[-1, 0] += box_length

    energy_plain = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm, cell, 0)

    for use_switching_function in (False, True):
        energy_ref = model(
            atomic_numbers,
            charges_mm,
            xyz_qm,
            xyz_mm,
            cell,
            0,
            True,
            use_switching_function,
        )
        energy = model(
            atomic_numbers,
            charges_mm,
            xyz_qm_split,
            xyz_mm,
            cell,
            0,
            True,
            use_switching_function,
        )
        assert torch.allclose(energy, energy_ref, atol=1e-4)
        assert not torch.allclose(energy[1:], energy_plain[1:], atol=1e-4)

        if emle is not None:
            energy_emle = emle(
                atomic_numbers,
                charges_mm,
                xyz_qm,
                xyz_mm,
                cell,
                0,
                None,
                True,
                use_switching_function,
            )
            assert torch.allclose(energy[1:], energy_emle, atol=1e-4)


def test_ani2x_cutoff(atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check the cutoff and switching function options of ANI2xEMLE.
    """
    model = torch.jit.script(ANI2xEMLE(cutoff=6.0, switch_width=0.2))
    emle = torch.jit.script(EMLE(cutoff=6.0, switch_width=0.2))
    _check_cutoff_options(model, emle, atomic_numbers, charges_mm, xyz_qm, xyz_mm)


@pytest.mark.skipif(not has_mace, reason="mace-torch not installed")
@pytest.mark.skipif(not has_e3nn, reason="e3nn not installed")
def test_mace_cutoff(atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check the cutoff and switching function options of MACEEMLE.
    """
    try:
        model = MACEEMLE(cutoff=6.0, switch_width=0.2)
    except RuntimeError as e:
        pytest.skip(f"MACE model unavailable: {e}")
    model = torch.jit.script(model)
    emle = torch.jit.script(EMLE(cutoff=6.0, switch_width=0.2))
    _check_cutoff_options(model, emle, atomic_numbers, charges_mm, xyz_qm, xyz_mm)


@pytest.mark.skipif(not has_mace, reason="mace-torch not installed")
@pytest.mark.skipif(not has_e3nn, reason="e3nn not installed")
@pytest.mark.skipif(not has_emle_mace, reason="emle-mace not installed")
@pytest.mark.skipif(not has_emle_mace_model, reason="Test emle-mace model not found")
def test_emle_mace_cutoff(atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check the cutoff and switching function options of MACEEMLEJoint.
    """
    try:
        model = MACEEMLEJoint(mace_model=MACE_EMLE_MODEL, cutoff=6.0, switch_width=0.2)
    except RuntimeError as e:
        pytest.skip(f"MACEEMLEJoint model unavailable: {e}")
    model = torch.jit.script(model)
    _check_cutoff_options(model, None, atomic_numbers, charges_mm, xyz_qm, xyz_mm)


@pytest.mark.skipif(not has_deepmd, reason="deepmd-kit not installed")
def test_deepmd_cutoff(
    deepmd_model_path,
    deepmd_atomic_numbers,
    deepmd_charges_mm,
    deepmd_xyz_qm,
    deepmd_xyz_mm,
):
    """
    Check the cutoff and switching function options of DeePMDEMLE.
    """
    model = DeePMDEMLE(
        deepmd_model=deepmd_model_path,
        cutoff=6.0,
        switch_width=0.2,
        dtype=torch.float64,
    )
    model = torch.jit.script(model)
    emle = EMLE(
        cutoff=6.0,
        switch_width=0.2,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    emle = torch.jit.script(emle)
    _check_cutoff_options(
        model,
        emle,
        deepmd_atomic_numbers,
        deepmd_charges_mm,
        deepmd_xyz_qm,
        deepmd_xyz_mm,
    )


@pytest.mark.parametrize("script", [False, True])
def test_preprocess_function(script, atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that the public preprocess function matches the pre-processing
    performed by EMLE.forward.
    """
    cutoff = 6.0
    box_length = 30.0
    cell = box_length * torch.eye(3, dtype=xyz_qm.dtype, device=xyz_qm.device)

    model = EMLE(cutoff=cutoff, dtype=dtype, device=device)
    func = torch.jit.script(preprocess) if script else preprocess

    # Split the QM region across the periodic boundary.
    xyz_qm = xyz_qm.detach().clone()
    xyz_qm[-1, 0] += box_length
    xyz_mm = xyz_mm.detach()

    for use_switching_function in (False, True):
        energy_ref = model(
            atomic_numbers,
            charges_mm,
            xyz_qm,
            xyz_mm,
            cell,
            preprocess=True,
            use_switching_function=use_switching_function,
        )

        x, y, q = func(
            atomic_numbers,
            charges_mm,
            xyz_qm,
            xyz_mm,
            cell,
            cutoff,
            use_switching_function=use_switching_function,
        )
        energy = model(atomic_numbers, q, x, y, cell)
        assert torch.allclose(energy, energy_ref)

        # Batched inputs with a batched cell.
        z_batch = atomic_numbers.unsqueeze(0).repeat(2, 1)
        q_batch = charges_mm.unsqueeze(0).repeat(2, 1)
        x_batch = xyz_qm.unsqueeze(0).repeat(2, 1, 1)
        y_batch = xyz_mm.unsqueeze(0).repeat(2, 1, 1)
        cell_batch = cell.unsqueeze(0).repeat(2, 1, 1)

        energy_ref = model(
            z_batch,
            q_batch,
            x_batch,
            y_batch,
            cell_batch,
            preprocess=True,
            use_switching_function=use_switching_function,
        )

        x, y, q = func(
            z_batch,
            q_batch,
            x_batch,
            y_batch,
            cell_batch,
            cutoff,
            use_switching_function=use_switching_function,
        )
        energy = model(z_batch, q, x, y, cell_batch)
        assert torch.allclose(energy, energy_ref)


@pytest.mark.parametrize("precision", [torch.float32, torch.float64])
def test_switching_vanishing_width(precision):
    """
    Check that a switching width too small to resolve gives a hard cutoff,
    rather than NaN, at the cutoff.
    """
    from emle.models._utils import _switching_function

    r = torch.tensor([2.9, 3.0, 3.1], dtype=precision, device=device)
    switch = _switching_function(r, 3.0, 1e-17)
    expected = torch.tensor([1.0, 1.0, 0.0], dtype=precision, device=device)
    assert torch.equal(switch, expected)


@pytest.mark.parametrize("use_fused_ops", [False, True])
def test_mm_atom_on_qm_atom(use_fused_ops, atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that a zero-charge MM atom on top of a QM atom, e.g. padding at the
    origin, gives finite energies and gradients and changes nothing.
    """
    if use_fused_ops:
        _require_fused_ops(torch.device(device).type)
    model = EMLE(use_fused_ops=use_fused_ops, dtype=torch.float64, device=device)

    # Move the first QM atom to the origin.
    origin = xyz_qm.detach()[0].to(torch.float64)
    xyz_qm = xyz_qm.detach().to(torch.float64) - origin
    xyz_mm = xyz_mm.detach().to(torch.float64) - origin
    charges_mm = charges_mm.to(torch.float64)
    n_mm = xyz_mm.shape[0]

    def run(y, q):
        x = xyz_qm.clone().requires_grad_()
        y = y.clone().requires_grad_()
        q = q.clone().requires_grad_()
        energy = model(atomic_numbers, q, x, y)
        return (energy,) + torch.autograd.grad(energy.sum(), (x, y, q))

    pad = torch.zeros(1, 3, dtype=torch.float64, device=device)
    result = run(torch.cat((xyz_mm, pad)), torch.cat((charges_mm, pad[:, 0])))
    expected = run(xyz_mm, charges_mm)

    for a in result:
        assert torch.isfinite(a).all()
    assert torch.allclose(result[0], expected[0], rtol=1e-10, atol=1e-12)
    assert torch.allclose(result[1], expected[1], rtol=1e-10, atol=1e-12)
    assert torch.allclose(result[2][:n_mm], expected[2], rtol=1e-10, atol=1e-12)
    assert torch.allclose(result[3][:n_mm], expected[3], rtol=1e-10, atol=1e-12)


def _create_cutoff_model(name, **kwargs):
    """
    Create a model for the set_cutoff tests, skipping if it is unavailable.
    """
    if name == "EMLE":
        return EMLE(**kwargs)
    if name == "ANI2xEMLE":
        return ANI2xEMLE(**kwargs)
    if not (has_mace and has_e3nn):
        pytest.skip("mace-torch not installed")
    return _create_mace_model(False, **kwargs)


@pytest.mark.parametrize("name", ["EMLE", "ANI2xEMLE", "MACEEMLE"])
@pytest.mark.parametrize("script", [False, True])
def test_set_cutoff(name, script, atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that a model gives the same energies and forces after set_cutoff as
    a model created with the same cutoff and switching width.
    """
    kwargs = dict(dtype=torch.float64, device=device)
    model = _create_cutoff_model(name, cutoff=12.0, switch_width=0.2, **kwargs)
    model.set_cutoff(6.0, 0.1)
    reference = _create_cutoff_model(name, cutoff=6.0, switch_width=0.1, **kwargs)

    assert (model.cutoff, model.switch_width) == (6.0, 0.1)
    if name != "EMLE":
        assert (model._emle.cutoff, model._emle.switch_width) == (6.0, 0.1)

    if script:
        buffer = io.BytesIO()
        torch.jit.save(torch.jit.script(model), buffer)
        buffer.seek(0)
        model = torch.jit.load(buffer)

    cell = 14.0 * torch.eye(3, dtype=torch.float64, device=device)

    def run(m, preprocess, use_switching_function):
        x = xyz_qm.detach().to(torch.float64).requires_grad_()
        y = xyz_mm.detach().to(torch.float64).requires_grad_()
        energy = m(
            atomic_numbers,
            charges_mm.to(torch.float64),
            x,
            y,
            cell=cell,
            preprocess=preprocess,
            use_switching_function=use_switching_function,
        )
        return (energy,) + torch.autograd.grad(energy.sum(), (x, y))

    for preprocess in (False, True):
        for use_switching_function in (False, True):
            flags = (preprocess, use_switching_function)
            for a, b in zip(run(model, *flags), run(reference, *flags)):
                assert torch.allclose(a, b, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("name", ["EMLE", "ANI2xEMLE", "MACEEMLE"])
def test_set_cutoff_values(name):
    """
    Check that set_cutoff keeps the switching width when it isn't given,
    rejects invalid values, and that the model and any inner EMLE model
    report the same values.
    """
    model = _create_cutoff_model(name, cutoff=12.0, switch_width=0.2, device=device)

    def values():
        result = (model.cutoff, model.switch_width)
        if name != "EMLE":
            assert (model._emle.cutoff, model._emle.switch_width) == result
        return result

    model.set_cutoff(8)
    assert values() == (8.0, 0.2)
    assert isinstance(model.cutoff, float)

    for cutoff, switch_width, error in (
        (0.0, None, ValueError),
        (-1.0, None, ValueError),
        ("8", None, TypeError),
        (8.0, 0.0, ValueError),
        (8.0, -0.1, ValueError),
        (8.0, 1.5, ValueError),
        (8.0, "0.1", TypeError),
    ):
        with pytest.raises(error):
            model.set_cutoff(cutoff, switch_width)
        assert values() == (8.0, 0.2)

    model.set_cutoff(None)
    assert values() == (None, 0.2)


@pytest.mark.parametrize("name", ["EMLE", "ANI2xEMLE", "MACEEMLE"])
def test_is_emle_scripted(name):
    """
    Check that the _is_emle flag survives scripting, saving and loading.
    """
    model = torch.jit.script(_create_cutoff_model(name))
    buffer = io.BytesIO()
    torch.jit.save(model, buffer)
    buffer.seek(0)
    loaded = torch.jit.load(buffer)

    assert model._is_emle
    assert loaded._is_emle


@pytest.mark.parametrize("name", ["ANI2xEMLE", "MACEEMLE"])
def test_batched_qm_charge(name, atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that scripted composite models accept a tensor QM charge, with
    a charge for each batch element.
    """
    model = torch.jit.script(
        _create_cutoff_model(name, dtype=torch.float64, device=device)
    )
    charges_mm = charges_mm.to(torch.float64)
    xyz_qm = xyz_qm.detach().to(torch.float64)
    xyz_mm = xyz_mm.detach().to(torch.float64)

    def run(charge, batch_size):
        return model(
            atomic_numbers.unsqueeze(0).repeat(batch_size, 1),
            charges_mm.unsqueeze(0).repeat(batch_size, 1),
            xyz_qm.unsqueeze(0).repeat(batch_size, 1, 1),
            xyz_mm.unsqueeze(0).repeat(batch_size, 1, 1),
            qm_charge=charge,
        )

    energy_neutral = run(0, 1)[:, 0]
    energy_charged = run(1, 1)[:, 0]
    assert not torch.allclose(energy_neutral, energy_charged)

    energy = run(torch.tensor([0, 1], device=device), 2)
    assert torch.allclose(energy[:, 0], energy_neutral)
    assert torch.allclose(energy[:, 1], energy_charged)

    energy = run(torch.tensor(1, device=device), 2)
    assert torch.allclose(energy[:, 0], energy_charged)
    assert torch.allclose(energy[:, 1], energy_charged)

    with pytest.raises(Exception, match="one charge per batch element"):
        run(torch.tensor([0], device=device), 2)


def test_switching_inner_region(atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that the switching function doesn't change the energy when every
    QM/MM pair is closer than the start of the switching region.
    """
    model = EMLE(cutoff=1000.0, dtype=torch.float64, device=device)
    args = (
        atomic_numbers,
        charges_mm.to(torch.float64),
        xyz_qm.detach().to(torch.float64),
        xyz_mm.detach().to(torch.float64),
    )
    energy = model(*args, use_switching_function=True)
    energy_ref = model(*args)
    assert torch.allclose(energy, energy_ref, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("script", [False, True])
def test_box_too_small(script, atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that a warning is given once when half the smallest perpendicular
    box width doesn't exceed the cutoff plus the radius of the QM region, and
    that an error is raised for a singular cell that isn't zero.
    """
    import warnings

    if script and torch.device(device).type == "cuda":
        pytest.skip("The cell isn't checked by scripted models on CUDA")

    # The QM region has a radius of about 4.5 A, so a 6 A cutoff needs half
    # the box width to exceed about 10.5 A.
    def run(box_length):
        model = EMLE(cutoff=6.0, dtype=dtype, device=device)
        if script:
            model = torch.jit.script(model)
        cell = box_length * torch.eye(3, dtype=dtype, device=device)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(2):
                model(atomic_numbers, charges_mm, xyz_qm, xyz_mm, cell, preprocess=True)
        return [w for w in caught if "radius of the QM region" in str(w.message)]

    assert len(run(20.0)) == 1
    assert len(run(24.0)) == 0

    model = EMLE(cutoff=6.0, dtype=dtype, device=device)
    if script:
        model = torch.jit.script(model)
    slab = torch.diag(torch.tensor([30.0, 30.0, 0.0], dtype=dtype, device=device))
    with pytest.raises((ValueError, torch.jit.Error), match="must not be singular"):
        model(atomic_numbers, charges_mm, xyz_qm, xyz_mm, slab, preprocess=True)


@pytest.mark.parametrize("script", [False, True])
@pytest.mark.parametrize("subnormal", [False, True])
def test_singular_cell(script, subnormal, atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that a singular cell, either zero or of subnormal values, is
    treated as non-periodic.
    """
    model = EMLE(cutoff=6.0, dtype=dtype, device=device)
    if script:
        model = torch.jit.script(model)

    cell = torch.zeros(3, 3, dtype=dtype, device=device)
    if subnormal:
        tiny = torch.finfo(dtype).tiny
        cell = tiny * torch.tensor(
            [[0.5, -0.25, 0.125], [0.0625, 0.5, -0.03125], [0.25, 0.0, 0.5]],
            dtype=dtype,
            device=device,
        )
        assert (cell.abs() < tiny).all()

    def run(c):
        x = xyz_qm.detach().clone().requires_grad_()
        y = xyz_mm.detach().clone().requires_grad_()
        energy = model(
            atomic_numbers,
            charges_mm,
            x,
            y,
            c,
            preprocess=True,
            use_switching_function=True,
        )
        return (energy,) + torch.autograd.grad(energy.sum(), (x, y))

    for a, b in zip(run(cell), run(None)):
        assert torch.isfinite(a).all()
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6)


def test_cell_dtype(atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that the cell is converted to the dtype of the model.
    """
    model = EMLE(cutoff=6.0, dtype=torch.float64, device=device)
    cell = 30.0 * torch.eye(3, dtype=torch.float32, device=device)
    args = (
        atomic_numbers,
        charges_mm.to(torch.float64),
        xyz_qm.detach().to(torch.float64),
        xyz_mm.detach().to(torch.float64),
    )

    for preprocess in (False, True):
        energy = model(*args, cell, preprocess=preprocess, use_switching_function=True)
        energy_ref = model(
            *args,
            cell.to(torch.float64),
            preprocess=preprocess,
            use_switching_function=True,
        )
        assert torch.equal(energy, energy_ref)


@pytest.mark.skipif(not has_sire, reason="sire is not installed")
def test_static_energy_sire():
    """
    Check the static embedding energy of Sire's alanine dipeptide test system
    with pre-processing and switching, which re-image the MM atoms about the
    QM region centre and switch each MM charge by its distance to the nearest
    QM atom.
    """
    import ase

    import sire as sr

    mols = sr.load_test_files("ala.crd", "ala.top")
    atomic_numbers = torch.tensor(
        [element.num_protons() for element in mols[0].property("element")],
        dtype=torch.int64,
        device=device,
    )
    xyz_qm = torch.tensor(sr.io.get_coords_array(mols[0]), dtype=dtype, device=device)
    mm_atoms = mols["water"].atoms()
    charges_mm = torch.tensor(
        [atom.property("charge").value() for atom in mm_atoms],
        dtype=dtype,
        device=device,
    )
    xyz_mm = torch.tensor(sr.io.get_coords_array(mm_atoms), dtype=dtype, device=device)
    dims = mols.property("space").dimensions()
    cell = torch.diag(
        torch.tensor(
            [dims.x().value(), dims.y().value(), dims.z().value()],
            dtype=dtype,
            device=device,
        )
    )

    model = EMLE(cutoff=7.5, switch_width=0.2, dtype=dtype, device=device)
    energy = model(
        atomic_numbers,
        charges_mm,
        xyz_qm,
        xyz_mm,
        cell,
        preprocess=True,
        use_switching_function=True,
    )

    # Applying the cutoff and switching to each QM/MM pair instead gives
    # -1667 or +683 kJ/mol.
    hartree_to_kj_mol = ase.units.Hartree / ase.units.kJ * ase.units.mol
    static = energy[0].sum().item() * hartree_to_kj_mol
    assert abs(static + 97.95) < 1.0


@pytest.mark.skipif(not has_sire, reason="sire is not installed")
@pytest.mark.parametrize("use_switching_function", [False, True])
def test_preprocess_vs_sire(tmp_path, monkeypatch, use_switching_function):
    """
    Check that the pre-processing performed by EMLE.forward when
    'preprocess=True' (make whole, minimum image, hard cutoff) reproduces
    the electrostatic embedding energy computed by a real Sire QM/MM engine.
    Sire's embedding is subtractive, so its energy is the EMLE energy minus
    the Coulomb energy between the QM atoms' MM charges and the pre-processed
    MM charges, which is bare Coulomb with PME.
    """
    import ase
    import openmm

    import sire as sr

    mols = sr.load_test_files("ala.crd", "ala.top")
    cutoff = 7.5
    switch_width = 0.2

    # Instantiate the default EMLE model.
    model = EMLE(cutoff=cutoff, switch_width=switch_width, dtype=dtype, device=device)

    # 'sr.qm.emle' writes a TorchScript copy of the model to a file named
    # after the model's class in the current working directory.
    monkeypatch.chdir(tmp_path)

    # Reference calculation.
    qm_mols, engine = sr.qm.emle(
        mols,
        mols[0],
        model,
        cutoff=f"{cutoff}A",
        neighbour_list_frequency=0,
        switch_width=switch_width if use_switching_function else 0.0,
    )

    # Build the OpenMM system/context.
    d = qm_mols.dynamics(
        timestep="1fs",
        constraint="none",
        platform="cpu",
        qm_engine=engine,
        lambda_interpolate=1.0,
    )
    context = d._d._omm_mols

    # Get the EMLE force from the OpenMM system.
    qm_forces = [f for f in context.getSystem().getForces() if "QMForce" in f.getName()]
    assert len(qm_forces) == 1, "Could not find the QM force in the OpenMM system"
    qm_force = qm_forces[0]

    # Get the EMLE energy from the OpenMM context.
    state = context.getState(getEnergy=True, groups={qm_force.getForceGroup()})
    energy_ref_kj_mol = state.getPotentialEnergy().value_in_unit(
        openmm.unit.kilojoule_per_mole
    )

    # Convert from kJ/mol to Hartree, the energy unit used by the EMLE model.
    hartree_to_kj_mol = ase.units.Hartree / ase.units.kJ * ase.units.mol
    energy_ref = torch.tensor(
        energy_ref_kj_mol / hartree_to_kj_mol, dtype=dtype, device=device
    )

    # Test energies.
    atomic_numbers = torch.tensor(
        [element.num_protons() for element in mols[0].property("element")],
        dtype=torch.int64,
        device=device,
    )
    xyz_qm = torch.tensor(sr.io.get_coords_array(mols[0]), dtype=dtype, device=device)
    charges_qm = torch.tensor(
        [atom.property("charge").value() for atom in mols[0].atoms()],
        dtype=dtype,
        device=device,
    )

    mm_atoms_all = mols["water"].atoms()

    charges_mm_all = torch.tensor(
        [atom.property("charge").value() for atom in mm_atoms_all],
        dtype=dtype,
        device=device,
    )
    xyz_mm_all = torch.tensor(
        sr.io.get_coords_array(mm_atoms_all), dtype=dtype, device=device
    )

    # Get the cell.
    dims = mols.property("space").dimensions()
    cell = torch.diag(
        torch.tensor(
            [dims.x().value(), dims.y().value(), dims.z().value()],
            dtype=dtype,
            device=device,
        )
    )

    # Make sure the model can be converted to TorchScript.
    model = torch.jit.script(model)

    def energy(xyz_qm, xyz_mm):
        energy_emle = model(
            atomic_numbers,
            charges_mm_all,
            xyz_qm,
            xyz_mm,
            cell,
            0,
            None,
            True,
            use_switching_function,
        )
        xyz_qm, xyz_mm, charges_mm = preprocess(
            atomic_numbers,
            charges_mm_all,
            xyz_qm,
            xyz_mm,
            cell,
            cutoff,
            switch_width,
            use_switching_function,
        )
        r = torch.cdist(xyz_qm, xyz_mm) / ase.units.Bohr
        energy_coulomb = (charges_qm.unsqueeze(1) * charges_mm.unsqueeze(0) / r).sum()
        return energy_emle.sum() - energy_coulomb

    energy_test = energy(xyz_qm, xyz_mm_all)

    assert torch.allclose(energy_ref, energy_test, atol=1e-5)

    # Reference forces from OpenMM (kJ/mol/nm), QM force group only.
    state = context.getState(getForces=True, groups={qm_force.getForceGroup()})
    forces_ref = torch.tensor(
        state.getForces(asNumpy=True).value_in_unit(
            openmm.unit.kilojoule_per_mole / openmm.unit.nanometer
        ),
        dtype=dtype,
        device=device,
    )

    # Convert to Hartree/Å.
    forces_ref = forces_ref / hartree_to_kj_mol / 10.0

    # Model forces via autograd.
    xyz_qm.requires_grad_(True)
    xyz_mm_all.requires_grad_(True)
    energy_test = energy(xyz_qm, xyz_mm_all)
    grad_qm, grad_mm = torch.autograd.grad(energy_test, [xyz_qm, xyz_mm_all])
    forces_test = -torch.cat([grad_qm, grad_mm])

    assert torch.allclose(forces_ref, forces_test, atol=1e-6)


def test_emle_dense_aev():
    """
    Check that the dense AEV implementation (used for CUDA graph capture)
    reproduces TorchANI's AEVs and their gradients, including for a
    zero-padded batch.
    """
    z = numpy.load("tests/input/atomic_numbers.npy")
    xyz = numpy.load("tests/input/xyz_qm.npy")

    model = EMLE(device=torch.device("cpu"), dtype=torch.float64)
    computer = model._emle_base._emle_aev_computer
    torchani_computer = computer._aev_computer

    # A batch of the molecule and a padded copy of a fragment of it.
    atomic_numbers = torch.tensor(numpy.stack([z, z]), dtype=torch.int64)
    atomic_numbers[1, 15:] = 0
    positions = torch.tensor(numpy.stack([xyz, xyz]), dtype=torch.float64)
    positions[1, 15:] = 0.0
    species = computer._zid_map[model._emle_base._species_map[atomic_numbers]]

    x1 = positions.clone().requires_grad_(True)
    x2 = positions.clone().requires_grad_(True)
    aev_ref = torchani_computer(species, x1)
    radial = torchani_computer.radial
    angular = torchani_computer.angular
    aev = computer._dense_aev(
        species,
        x2,
        torchani_computer.num_species,
        radial.eta,
        radial.shifts,
        radial.cutoff,
        angular.eta,
        angular.zeta,
        angular.shifts,
        angular.sections,
        angular.cutoff,
    )
    assert torch.allclose(aev, aev_ref, rtol=1e-12, atol=1e-14)

    gen = torch.Generator().manual_seed(0)
    w = torch.randn(aev.shape, dtype=torch.float64, generator=gen)
    (g_ref,) = torch.autograd.grad((aev_ref * w).sum(), x1)
    (g,) = torch.autograd.grad((aev * w).sum(), x2)
    assert torch.allclose(g, g_ref, rtol=1e-10, atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("num_species", [5, 7])
def test_fused_aev(num_species):
    """
    Check that the fused AEV operator reproduces TorchANI's AEVs and their
    gradients for different numbers of species, including for a zero-padded
    batch.
    """
    from emle.models._emle_aev_computer import EMLEAEVComputer

    _require_fused_ops("cuda")

    device = torch.device("cuda")
    dtype = torch.float64
    computer = EMLEAEVComputer(
        num_species=num_species, device=device, dtype=dtype, fused=True
    )
    torchani_computer = computer._aev_computer

    xyz = numpy.load("tests/input/xyz_qm.npy")
    gen = torch.Generator().manual_seed(0)
    species = torch.randint(0, num_species, (2, len(xyz)), generator=gen)
    species[1, 15:] = -1
    species = species.to(device)
    positions = torch.tensor(numpy.stack([xyz, xyz]), dtype=dtype, device=device)
    positions[1, 15:] = 0.0

    x1 = positions.clone().requires_grad_(True)
    x2 = positions.clone().requires_grad_(True)
    aev_ref = torchani_computer(species, x1)
    aev = computer._compute_aev(species, x2)
    assert aev.shape == aev_ref.shape
    assert torch.allclose(aev, aev_ref, rtol=1e-10, atol=1e-12)

    # Models saved before num_species was added call the op without it.
    if num_species == 7:
        p = computer._fused_params
        with torch.no_grad():
            aev_default = torch.ops.emle.aev(species, positions, *p)
        assert torch.allclose(aev_default, aev.detach(), rtol=1e-12, atol=1e-14)

    w = torch.randn(aev.shape, dtype=dtype, generator=gen).to(device)
    (g_ref,) = torch.autograd.grad((aev_ref * w).sum(), x1)
    (g,) = torch.autograd.grad((aev * w).sum(), x2)
    assert torch.allclose(g, g_ref, rtol=1e-8, atol=1e-10)


def test_fused_aev_shifts():
    """
    Check that fused AEVs reject hyperparameters with shift counts that the
    fused operator doesn't support.
    """
    from emle.models._emle_aev_computer import EMLEAEVComputer, get_default_hypers

    _require_fused_ops("cpu")

    hypers = get_default_hypers(torch.device("cpu"), torch.float64)
    hypers["ShfR"] = hypers["ShfR"][:8]
    with pytest.raises(ValueError, match="16 radial shifts"):
        EMLEAEVComputer(hypers=hypers, dtype=torch.float64, fused=True)


@pytest.mark.parametrize("model_class", [EMLE, ANI2xEMLE])
@pytest.mark.parametrize("dense_aev", [False, True])
def test_padded_gradients(model_class, dense_aev):
    """
    Check that a zero-padded batch gives the same energies and gradients as
    the unpadded configurations, with zero gradients for the padding atoms.
    """
    dtype = torch.float64
    z = torch.tensor(numpy.load("tests/input/atomic_numbers.npy"))
    xyz_qm = torch.tensor(numpy.load("tests/input/xyz_qm.npy"), dtype=dtype)
    xyz_mm = torch.tensor(numpy.load("tests/input/xyz_mm.npy"), dtype=dtype)
    charges_mm = torch.tensor(numpy.load("tests/input/charges_mm.npy"), dtype=dtype)
    n = 15

    model = torch.jit.script(
        model_class(device=torch.device("cpu"), dtype=dtype, dense_aev=dense_aev)
    )

    def run(atomic_numbers, x, y, q):
        x = x.clone().requires_grad_(True)
        y = y.clone().requires_grad_(True)
        energy = model(atomic_numbers, q, x, y)
        return (energy,) + torch.autograd.grad(energy.sum(), (x, y))

    # A batch of the molecule and a zero-padded fragment of it.
    atomic_numbers = torch.stack([z, z])
    atomic_numbers[1, n:] = -1
    x = torch.stack([xyz_qm, xyz_qm])
    x[1, n:] = 0.0
    y = torch.stack([xyz_mm, xyz_mm])
    q = torch.stack([charges_mm, charges_mm])
    energy, grad_qm, grad_mm = run(atomic_numbers, x, y, q)

    for i, size in enumerate((len(z), n)):
        expected = run(z[:size], xyz_qm[:size], xyz_mm, charges_mm)
        assert torch.allclose(energy[:, i], expected[0][:, 0], rtol=1e-10, atol=1e-12)
        assert torch.allclose(grad_qm[i, :size], expected[1], rtol=1e-10, atol=1e-12)
        assert torch.allclose(grad_mm[i], expected[2], rtol=1e-10, atol=1e-12)
    assert torch.all(grad_qm[1, n:] == 0.0)


def _require_fused_ops(device):
    """
    Build the fused operators, failing if they can't be built, and skip if
    the CUDA kernels are needed but there is no CUDA toolkit.
    """
    from emle._ops import load_ops

    if not load_ops() and device == "cuda":
        pytest.skip("fused CUDA operators need a CUDA toolkit")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("use_fused_ops", [False, True])
@pytest.mark.parametrize("preprocess", [False, True])
def test_emle_cuda_graph(
    use_fused_ops, preprocess, atomic_numbers, charges_mm, xyz_qm, xyz_mm
):
    """
    Check that a TorchScript EMLE model with dense AEVs, or with the fused
    operators, can be captured in a CUDA graph, and that replaying the graph
    for new coordinates gives the same energy and forces as the standard model.
    """
    if use_fused_ops:
        _require_fused_ops("cuda")
    device = torch.device("cuda")
    z = atomic_numbers.to(device)
    q = charges_mm.to(device)
    cutoff = 6.0 if preprocess else None
    cell = None
    if preprocess:
        cell = 30.0 * torch.eye(3, dtype=xyz_qm.dtype, device=device)
    reference = EMLE(device=device, cutoff=cutoff)
    model = torch.jit.script(
        EMLE(
            device=device,
            cutoff=cutoff,
            dense_aev=not use_fused_ops,
            use_fused_ops=use_fused_ops,
        )
    )

    x = xyz_qm.detach().clone().to(device).requires_grad_(True)
    y = xyz_mm.detach().clone().to(device).requires_grad_(True)

    def step():
        energy = model(z, q, x, y, cell, 0, None, preprocess, preprocess).sum()
        return (energy,) + torch.autograd.grad(energy, (x, y))

    # Warm up on a side stream, as required before capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = step()

    # Replay with displaced coordinates.
    with torch.no_grad():
        x.add_(0.01)
        y.sub_(0.01)
    graph.replay()

    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = y.detach().clone().requires_grad_(True)
    energy = reference(z, q, x_ref, y_ref, cell, 0, None, preprocess, preprocess)
    energy = energy.sum()
    expected = (energy,) + torch.autograd.grad(energy, (x_ref, y_ref))
    for a, b in zip(outputs, expected):
        assert torch.allclose(a, b, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("use_fused_ops", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ani2x_capturable(
    use_fused_ops, dtype, atomic_numbers, charges_mm, xyz_qm, xyz_mm
):
    """
    Check that the capturable in vacuo path of ANI2xEMLE, with dense AEVs or
    the fused operators, gives the same energies and gradients as TorchANI.
    """
    if use_fused_ops:
        _require_fused_ops("cpu")
    reference = torch.jit.script(ANI2xEMLE(dtype=dtype))
    model = torch.jit.script(
        ANI2xEMLE(dtype=dtype, dense_aev=not use_fused_ops, use_fused_ops=use_fused_ops)
    )

    atol = 1e-5 if dtype == torch.float32 else 1e-10

    # A batch of the molecule and a zero-padded fragment of it.
    z = atomic_numbers.unsqueeze(0).repeat(2, 1)
    z[1, -4:] = -1
    q = charges_mm.to(dtype).unsqueeze(0).repeat(2, 1)
    x = xyz_qm.detach().to(dtype).unsqueeze(0).repeat(2, 1, 1)
    x[1, -4:] = 0.0
    y = xyz_mm.detach().to(dtype).unsqueeze(0).repeat(2, 1, 1)

    results = []
    for m in (reference, model):
        x_m = x.clone().requires_grad_(True)
        y_m = y.clone().requires_grad_(True)
        energy = m(z, q, x_m, y_m)
        results.append((energy,) + torch.autograd.grad(energy.sum(), (x_m, y_m)))
    for a, b in zip(*results):
        assert torch.allclose(a, b, rtol=0.0, atol=atol)
        assert torch.isfinite(b).all()


def test_ani2x_capturable_buffers():
    """
    Check that the element map of the capturable ANI2xEMLE path is a buffer,
    so that TorchScript models move it between devices, and that it isn't
    saved in the state dict.
    """
    model = ANI2xEMLE(dense_aev=True, device=device)
    assert "_elem_idx_map" in dict(model.named_buffers())
    assert "_elem_idx_map" in dict(torch.jit.script(model).named_buffers())
    assert "_elem_idx_map" not in model.state_dict()


@pytest.mark.parametrize("script", [False, True])
def test_ani2x_capturable_elements(script, atomic_numbers, charges_mm, xyz_qm, xyz_mm):
    """
    Check that the capturable ANI2xEMLE path rejects unsupported elements.
    """
    if script and torch.device(device).type == "cuda":
        pytest.skip("Elements aren't checked by scripted capturable models on CUDA")

    model = ANI2xEMLE(dense_aev=True, device=device)
    if script:
        model = torch.jit.script(model)

    # Sodium isn't supported by ANI2x.
    unsupported = atomic_numbers.clone()
    unsupported[0] = 11
    with pytest.raises((ValueError, torch.jit.Error), match="does not support"):
        model(unsupported, charges_mm, xyz_qm, xyz_mm)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("use_fused_ops", [False, True])
@pytest.mark.parametrize("preprocess", [False, True])
@pytest.mark.parametrize("script", [False, True])
def test_ani2x_cuda_graph(
    use_fused_ops, preprocess, script, atomic_numbers, charges_mm, xyz_qm, xyz_mm
):
    """
    Check that an ANI2xEMLE model with dense AEVs, or with the fused
    operators, can be captured in a CUDA graph, with or without TorchScript,
    and that replaying the graph for new coordinates gives the same energy
    and forces as the standard model.
    """
    if use_fused_ops:
        _require_fused_ops("cuda")
    device = torch.device("cuda")
    z = atomic_numbers.to(device)
    q = charges_mm.to(device)
    cutoff = 6.0 if preprocess else None
    cell = None
    if preprocess:
        cell = 30.0 * torch.eye(3, dtype=xyz_qm.dtype, device=device)
    reference = ANI2xEMLE(device=device, cutoff=cutoff)
    model = ANI2xEMLE(
        device=device,
        cutoff=cutoff,
        dense_aev=not use_fused_ops,
        use_fused_ops=use_fused_ops,
    )
    if script:
        model = torch.jit.script(model)

    x = xyz_qm.detach().clone().to(device).requires_grad_(True)
    y = xyz_mm.detach().clone().to(device).requires_grad_(True)

    def step():
        energy = model(z, q, x, y, cell, 0, preprocess, preprocess).sum()
        return (energy,) + torch.autograd.grad(energy, (x, y))

    # Warm up on a side stream, as required before capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = step()

    # Replay with displaced coordinates.
    with torch.no_grad():
        x.add_(0.01)
        y.sub_(0.01)
    graph.replay()

    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = y.detach().clone().requires_grad_(True)
    energy = reference(z, q, x_ref, y_ref, cell, 0, preprocess, preprocess)
    energy = energy.sum()
    expected = (energy,) + torch.autograd.grad(energy, (x_ref, y_ref))
    for a, b in zip(outputs, expected):
        assert torch.allclose(a, b, rtol=1e-3, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_mace, reason="mace-torch not installed")
@pytest.mark.skipif(not has_e3nn, reason="e3nn not installed")
@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("use_fused_ops", [False, True])
@pytest.mark.parametrize("preprocess", [False, True])
@pytest.mark.parametrize("script", [False, True])
def test_mace_cuda_graph(
    joint, use_fused_ops, preprocess, script, atomic_numbers, charges_mm, xyz_qm, xyz_mm
):
    """
    Check that MACEEMLE and MACEEMLEJoint models with a dense graph can be
    captured in a CUDA graph, with or without TorchScript, and that replaying
    the graph for new coordinates gives the same energy and forces as the
    standard model.
    """
    if use_fused_ops:
        _require_fused_ops("cuda")
    device = torch.device("cuda")
    z = atomic_numbers.to(device)
    q = charges_mm.to(device)
    cutoff = 6.0 if preprocess else None
    cell = None
    if preprocess:
        cell = 30.0 * torch.eye(3, dtype=xyz_qm.dtype, device=device)
    reference = _create_mace_model(joint, device=device, cutoff=cutoff)
    model = _create_mace_model(
        joint,
        device=device,
        cutoff=cutoff,
        dense_graph=True,
        dense_aev=not use_fused_ops,
        use_fused_ops=use_fused_ops,
    )
    if script:
        # Save and load, as OpenMM-Torch does.
        buffer = io.BytesIO()
        torch.jit.save(torch.jit.script(model), buffer)
        buffer.seek(0)
        model = torch.jit.load(buffer)

    x = xyz_qm.detach().clone().to(device).requires_grad_(True)
    y = xyz_mm.detach().clone().to(device).requires_grad_(True)

    def step():
        energy = model(z, q, x, y, cell, 0, preprocess, preprocess).sum()
        return (energy,) + torch.autograd.grad(energy, (x, y))

    # Warm up on a side stream, as required before capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = step()

    # Replay with displaced coordinates.
    with torch.no_grad():
        x.add_(0.01)
        y.sub_(0.01)
    graph.replay()

    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = y.detach().clone().requires_grad_(True)
    energy = reference(z, q, x_ref, y_ref, cell, 0, preprocess, preprocess)
    energy = energy.sum()
    expected = (energy,) + torch.autograd.grad(energy, (x_ref, y_ref))
    for a, b in zip(outputs, expected):
        assert torch.allclose(a, b, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("method", ["electrostatic", "mechanical", "nonpol"])
@pytest.mark.parametrize("alpha_mode", ["fixed", "flexible"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA not available"
            ),
        ),
    ],
)
def test_emle_fused_ops(device, alpha_mode, method):
    """
    Check that a TorchScript EMLE model using the fused operators gives the
    same energies and gradients as the standard model (float64), and finite
    gradients for a zero-padded batch.
    """
    _require_fused_ops(device)
    device = torch.device(device)
    z = numpy.load("tests/input/atomic_numbers.npy")
    xyz = numpy.load("tests/input/xyz_qm.npy")
    xyz_mm = numpy.load("tests/input/xyz_mm.npy")
    q_mm = numpy.load("tests/input/charges_mm.npy")

    # A batch of the molecule and a zero-padded fragment of it.
    atomic_numbers = torch.tensor(numpy.stack([z, z]), dtype=torch.int64)
    atomic_numbers[1, 15:] = 0
    xyz_qm = torch.tensor(numpy.stack([xyz, xyz]), dtype=torch.float64)
    xyz_qm[1, 15:] = 0.0
    xyz_mm = torch.tensor(numpy.stack([xyz_mm, xyz_mm]), dtype=torch.float64)
    charges_mm = torch.tensor(numpy.stack([q_mm, q_mm]), dtype=torch.float64)
    atomic_numbers, xyz_qm, xyz_mm, charges_mm = (
        t.to(device) for t in (atomic_numbers, xyz_qm, xyz_mm, charges_mm)
    )

    kwargs = dict(
        alpha_mode=alpha_mode,
        method=method,
        device=device,
        dtype=torch.float64,
    )
    reference = EMLE(**kwargs)
    model = torch.jit.script(EMLE(use_fused_ops=True, **kwargs))

    def run(m):
        x = xyz_qm.clone().requires_grad_(True)
        y = xyz_mm.clone().requires_grad_(True)
        q = charges_mm.clone().requires_grad_(True)
        energy = m(atomic_numbers, q, x, y)
        weights = torch.tensor([[1.3], [0.7]], dtype=torch.float64, device=device)
        grads = torch.autograd.grad((energy * weights).sum(), (x, y, q))
        return (energy,) + grads

    expected = run(reference)
    result = run(model)
    for a, b in zip(result, expected):
        assert torch.isfinite(b).all()
        assert torch.allclose(a, b, rtol=1e-10, atol=1e-12)
        assert torch.isfinite(a).all()

    # Padding the MM region with zero charges at the origin, as Sire does,
    # changes nothing.
    n_mm = xyz_mm.shape[1]
    pad = torch.zeros(2, 10, 3, dtype=torch.float64, device=device)
    xyz_mm = torch.cat((xyz_mm, pad), dim=1)
    charges_mm = torch.cat((charges_mm, pad[..., 0]), dim=1)
    padded = run(model)
    assert torch.allclose(padded[0], result[0], rtol=1e-10, atol=1e-12)
    assert torch.allclose(padded[1], result[1], rtol=1e-10, atol=1e-12)
    for a, b in zip(padded[2:], result[2:]):
        assert torch.allclose(a[:, :n_mm], b, rtol=1e-10, atol=1e-12)
        assert torch.isfinite(a).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("method", ["electrostatic", "mechanical", "nonpol"])
@pytest.mark.parametrize("alpha_mode", ["fixed", "flexible"])
def test_emle_fused_ops_float32(alpha_mode, method):
    """
    Check that a TorchScript EMLE model using the fused CUDA operators in
    single precision gives the same energies and gradients as the standard
    model.
    """
    _require_fused_ops("cuda")
    device = torch.device("cuda")
    atomic_numbers, xyz_qm, xyz_mm, charges_mm = (
        torch.tensor(numpy.load(f"tests/input/{name}.npy"), device=device)
        for name in ("atomic_numbers", "xyz_qm", "xyz_mm", "charges_mm")
    )
    atomic_numbers = atomic_numbers.to(torch.int64)
    xyz_qm, xyz_mm, charges_mm = (
        t.to(torch.float32) for t in (xyz_qm, xyz_mm, charges_mm)
    )

    kwargs = dict(
        alpha_mode=alpha_mode,
        method=method,
        device=device,
        dtype=torch.float32,
    )
    reference = EMLE(**kwargs)
    model = torch.jit.script(EMLE(use_fused_ops=True, **kwargs))

    def run(m):
        x = xyz_qm.clone().requires_grad_(True)
        y = xyz_mm.clone().requires_grad_(True)
        q = charges_mm.clone().requires_grad_(True)
        energy = m(atomic_numbers, q, x, y)
        grads = torch.autograd.grad(energy.sum(), (x, y, q))
        return (energy,) + grads

    for a, b in zip(run(model), run(reference)):
        assert torch.allclose(a, b, rtol=1e-3, atol=1e-5)


@pytest.mark.skipif(not has_mace, reason="mace-torch not installed")
@pytest.mark.skipif(not has_e3nn, reason="e3nn not installed")
@pytest.mark.skipif(not has_emle_mace, reason="emle-mace not installed")
@pytest.mark.skipif(not has_emle_mace_model, reason="Test emle-mace model not found")
def test_emle_mace_flexible_alpha_requires_head():
    """
    Check that flexible alpha is rejected for a MACE model without the k_alpha
    head, rather than silently using fixed polarizabilities.
    """
    try:
        MACEEMLEJoint(mace_model=MACE_EMLE_MODEL)
    except RuntimeError as e:
        pytest.skip(f"MACEEMLEJoint model unavailable: {e}")

    with pytest.raises(ValueError, match="k_alpha head"):
        MACEEMLEJoint(mace_model=MACE_EMLE_MODEL, alpha_mode="flexible")


def test_static_multipoles():
    """
    Check the static_multipoles option and its resolution against the model.
    """
    from emle.models._utils import _sanitize_static_multipoles

    assert _sanitize_static_multipoles(None) is None
    assert _sanitize_static_multipoles("charges") == 0
    assert _sanitize_static_multipoles("Dipoles") == 1
    assert _sanitize_static_multipoles("quadrupoles") == 2
    for bad in (1, True, "octupoles"):
        with pytest.raises(ValueError):
            _sanitize_static_multipoles(bad)


@pytest.mark.skipif(not has_mace, reason="mace-torch not installed")
@pytest.mark.skipif(not has_e3nn, reason="e3nn not installed")
@pytest.mark.skipif(not has_emle_mace, reason="emle-mace not installed")
@pytest.mark.skipif(not has_emle_mace_model, reason="Test emle-mace model not found")
def test_emle_mace_static_multipoles_follow_model():
    """
    Check that MACEEMLEJoint uses the multipoles the model predicts by default
    and rejects requests for more.
    """
    try:
        model = MACEEMLEJoint(mace_model=MACE_EMLE_MODEL)
    except RuntimeError as e:
        pytest.skip(f"MACEEMLEJoint model unavailable: {e}")

    # The test model predates max_static_L and quadrupoles, so it predicts dipoles.
    assert model.max_static_L == 1
    model = MACEEMLEJoint(mace_model=MACE_EMLE_MODEL, static_multipoles="charges")
    assert model.max_static_L == 0
    with pytest.raises(ValueError, match="only predicts dipoles"):
        MACEEMLEJoint(mace_model=MACE_EMLE_MODEL, static_multipoles="quadrupoles")


def _write_aev_species_model(params, species_index, zid_map, filename):
    """
    Write a copy of an EMLE model whose AEV species k is AEV species
    species_index[k] of the original model, and EMLE species i is AEV species
    zid_map[i]. The AEV channels that are dropped must be unused.
    """
    import scipy.io

    n_old = int(params["computer_n_species"])
    n = len(species_index)
    old_pairs = {
        tuple(pair): i
        for i, pair in enumerate(torch.triu_indices(n_old, n_old).T.tolist())
    }

    # The channel of the original layout for each channel of the new one.
    index = []
    for k in species_index:
        index += range(16 * k, 16 * (k + 1))
    for a, c in torch.triu_indices(n, n).T.tolist():
        pair = old_pairs[tuple(sorted((species_index[a], species_index[c])))]
        start = 16 * n_old + 32 * pair
        index += range(start, start + 32)
    index = numpy.array(index)

    mask = params["aev_mask"].astype(bool)
    new_mask = mask[index]
    assert new_mask.sum() == mask.sum()
    position = numpy.cumsum(mask) - 1

    new_params = {k: v for k, v in params.items() if not k.startswith("__")}
    new_params["aev_mask"] = new_mask
    new_params["ref_aev"] = params["ref_aev"][..., position[index[new_mask]]]
    new_params["computer_n_species"] = n
    new_params["zid_map"] = numpy.array(list(zid_map) + [-1])
    scipy.io.savemat(filename, new_params)


@pytest.fixture(scope="module")
def aev_species_models(tmp_path_factory):
    """
    Equivalent copies of the default model with 5 AEV species, and with
    permuted AEV species.
    """
    import scipy.io
    from emle._resources import _fetch_default_model

    params = scipy.io.loadmat(_fetch_default_model(), squeeze_me=True)
    assert int(params["computer_n_species"]) == 7

    # EMLE species i is AEV species perm[i] in the permuted model.
    perm = [3, 0, 4, 1, 2]
    models = {
        "five": ([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]),
        "permuted": ([perm.index(k) for k in range(5)], perm),
    }
    directory = tmp_path_factory.mktemp("aev_species")
    filenames = []
    for name, (species_index, zid_map) in models.items():
        filename = str(directory / f"{name}.mat")
        _write_aev_species_model(params, species_index, zid_map, filename)
        filenames.append(filename)
    return filenames


@pytest.mark.parametrize("dense_aev", [False, True])
def test_ani2x_aev_species(aev_species_models, dense_aev):
    """
    Check that EMLE and ANI2xEMLE give the same embedding energy as the
    default model for equivalent models with fewer AEV species than ANI2x, and
    with permuted AEV species, so that the ANI2x AEVs are mapped to the feature
    layout of the EMLE model and the zid_map of the model is used.
    """
    dtype = torch.float64
    device = torch.device("cpu")
    z = torch.tensor(numpy.load("tests/input/atomic_numbers.npy"))
    xyz_qm = torch.tensor(numpy.load("tests/input/xyz_qm.npy"), dtype=dtype)
    xyz_mm = torch.tensor(numpy.load("tests/input/xyz_mm.npy"), dtype=dtype)
    charges_mm = torch.tensor(numpy.load("tests/input/charges_mm.npy"), dtype=dtype)
    inputs = (z, charges_mm, xyz_qm, xyz_mm)

    with torch.no_grad():
        expected = EMLE(device=device, dtype=dtype)(*inputs)
        for filename in aev_species_models:
            energy = EMLE(model=filename, device=device, dtype=dtype)(*inputs)
            assert torch.allclose(energy, expected, rtol=1e-10, atol=1e-12)

            model = ANI2xEMLE(
                emle_model=filename, device=device, dtype=dtype, dense_aev=dense_aev
            )
            energy = model(*inputs)[1:]
            assert torch.allclose(energy, expected, rtol=1e-8, atol=1e-10)


def test_ani2x_aev_species_mismatch(tmp_path):
    """
    Check that ANI2xEMLE rejects a model whose AEV mask doesn't match its
    number of AEV species.
    """
    import scipy.io
    from emle._resources import _fetch_default_model

    params = scipy.io.loadmat(_fetch_default_model(), squeeze_me=True)
    params = {k: v for k, v in params.items() if not k.startswith("__")}
    params["computer_n_species"] = 6
    params["zid_map"] = numpy.array([0, 1, 2, 3, 4, 5, -1])
    filename = str(tmp_path / "mismatch.mat")
    scipy.io.savemat(filename, params)

    with pytest.raises(ValueError, match="AEV mask"):
        ANI2xEMLE(emle_model=filename, device=torch.device("cpu"))


def test_ani2x_aev_species_shared(tmp_path):
    """
    Check that ANI2xEMLE rejects a model that puts two elements in the same
    AEV species, since ANI2x keeps each element in its own AEV block.
    """
    import scipy.io
    from emle._resources import _fetch_default_model

    params = scipy.io.loadmat(_fetch_default_model(), squeeze_me=True)
    params = {k: v for k, v in params.items() if not k.startswith("__")}
    params["zid_map"] = numpy.array([0, 1, 2, 3, 3, -1])
    filename = str(tmp_path / "shared.mat")
    scipy.io.savemat(filename, params)

    with pytest.raises(ValueError, match="same AEV species"):
        ANI2xEMLE(emle_model=filename, device=torch.device("cpu"))


def _padded_qm_batch():
    """
    A batch of the test molecule and a zero-padded fragment of it.
    """
    z = numpy.load("tests/input/atomic_numbers.npy")
    xyz = numpy.load("tests/input/xyz_qm.npy")
    atomic_numbers = torch.tensor(numpy.stack([z, z]), dtype=torch.int64)
    atomic_numbers[1, 15:] = 0
    xyz_qm = torch.tensor(numpy.stack([xyz, xyz]), dtype=torch.float64)
    xyz_qm[1, 15:] = 0.0
    return atomic_numbers, xyz_qm


def test_isotropic_polarizabilities_thole():
    """
    Check that the isotropic atomic polarizabilities agree with those used
    by the Thole loss during training, including for a zero-padded batch.
    """
    from emle.train._loss import TholeLoss

    atomic_numbers, xyz_qm = _padded_qm_batch()
    mask = atomic_numbers > 0
    base = EMLE(device=torch.device("cpu"), dtype=torch.float64)._emle_base
    _, _, _, A_thole = base(atomic_numbers, xyz_qm, torch.zeros(2, dtype=torch.float64))

    alpha = base.get_isotropic_polarizabilities_thole(A_thole, mask)
    alpha_ref = TholeLoss._get_alpha_atomic(A_thole, mask)
    assert alpha.shape == atomic_numbers.shape
    assert torch.allclose(alpha, alpha_ref, rtol=1e-12, atol=1e-12)
    assert torch.all(alpha[mask] > 0)
    assert torch.all(alpha[~mask] == 0)

    # The zeros of the padded atoms don't give non-finite gradients in an
    # expression that is singular at zero.
    A_thole_grad = A_thole.detach().requires_grad_()
    alpha_grad = base.get_isotropic_polarizabilities_thole(A_thole_grad, mask)
    (grad,) = torch.autograd.grad((alpha_grad ** (1.0 / 7.0)).sum(), A_thole_grad)
    assert torch.all(torch.isfinite(grad))


def test_electrostatics_undamped_induced_field():
    """
    Check that with damp_induced_field=False the induced dipoles respond to
    the field of the bare MM charges, that the default is the damped field,
    and that the option is rejected with the fused operators.
    """
    from emle.models.interactions import Electrostatics

    atomic_numbers, xyz_qm = _padded_qm_batch()
    xyz_mm = numpy.load("tests/input/xyz_mm.npy")
    q_mm = numpy.load("tests/input/charges_mm.npy")
    xyz_mm = torch.tensor(numpy.stack([xyz_mm, xyz_mm]), dtype=torch.float64)
    charges_mm = torch.tensor(numpy.stack([q_mm, 0.9 * q_mm]), dtype=torch.float64)
    inputs = (atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    mask = atomic_numbers > 0

    kwargs = {"device": torch.device("cpu"), "dtype": torch.float64}
    model = EMLE(**kwargs)
    model_undamped = EMLE(damp_induced_field=False, **kwargs)

    # The field is damped by default, and only the induced energy depends on
    # the option.
    E = model(*inputs)
    assert torch.equal(EMLE(damp_induced_field=True, **kwargs)(*inputs), E)
    E_undamped = model_undamped(*inputs)
    assert torch.equal(E_undamped[0], E[0])
    assert not torch.allclose(E_undamped[1], E[1], rtol=1e-2, atol=0.0)

    # Induced energy: -0.5 mu_ind . F, with F the field of the MM charges at
    # the QM atoms and mu_ind the response to the same field.
    _, _, _, A_thole = model._emle_base(
        atomic_numbers, xyz_qm, torch.zeros(2, dtype=torch.float64)
    )
    ANGSTROM_TO_BOHR = 1.8897261258369282
    rr = ((xyz_mm.unsqueeze(1) - xyz_qm.unsqueeze(2)) * ANGSTROM_TO_BOHR).numpy()
    r = numpy.linalg.norm(rr, axis=-1) + 1e-10
    w = mask.unsqueeze(-1).double().numpy()
    Q = charges_mm.unsqueeze(1).numpy()
    F = numpy.sum(-(w * Q / r**3)[..., None] * rr, axis=2).reshape(2, -1)
    mu_ind = numpy.linalg.solve(A_thole.detach().numpy(), F[..., None])[..., 0]
    E_ref = torch.tensor(-0.5 * numpy.sum(mu_ind * F, axis=1))
    assert torch.all(E_undamped[1] < 0)
    assert torch.allclose(E_undamped[1], E_ref, rtol=1e-12, atol=0.0)

    # Make sure the model can be converted to TorchScript.
    assert torch.equal(torch.jit.script(model_undamped)(*inputs), E_undamped)

    # Invalid options are rejected. The fused operators always damp the
    # field.
    with pytest.raises(TypeError):
        EMLE(damp_induced_field=1, **kwargs)
    with pytest.raises(ValueError, match="damp_induced_field"):
        Electrostatics(use_fused_ops=True, damp_induced_field=False)


def test_emle_base_static_methods_torchscript(tmp_path):
    """
    Test that a module that calls the static methods of the base model can be
    converted to TorchScript. This runs in a new process, since it must not
    depend on what has been compiled before.
    """
    import subprocess
    import sys

    code = """
import torch
from torch import Tensor
from typing import Tuple
from emle.models import EMLE


class Module(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self._base = base

    def forward(
        self,
        q_core: Tensor,
        q_val: Tensor,
        charges_mm: Tensor,
        mesh_data: Tuple[Tensor, Tensor, Tensor, Tensor],
        A_thole: Tensor,
        s: Tensor,
        mask: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        E_static = self._base.get_static_energy(q_core, q_val, charges_mm, mesh_data)
        E_ind = self._base.get_induced_energy(A_thole, charges_mm, s, mesh_data, mask)
        return E_static, E_ind


torch.jit.script(Module(EMLE(device=torch.device("cpu"))._emle_base))
"""
    script = tmp_path / "script.py"
    script.write_text(code)
    result = subprocess.run([sys.executable, str(script)], capture_output=True)
    assert result.returncode == 0, result.stderr.decode()


def _lj_system(_dtype=torch.float64):
    """
    The test system with Lennard-Jones parameters for the MM atoms, in
    Angstrom and Hartree. Sites with a negative charge are given parameters
    similar to those of a water oxygen, the others have no Lennard-Jones
    interaction.
    """
    atomic_numbers = torch.tensor(
        numpy.load("tests/input/atomic_numbers.npy"), dtype=torch.int64
    )
    q = numpy.load("tests/input/charges_mm.npy")
    charges_mm = torch.tensor(q, dtype=_dtype)
    xyz_qm = torch.tensor(numpy.load("tests/input/xyz_qm.npy"), dtype=_dtype)
    xyz_mm = torch.tensor(numpy.load("tests/input/xyz_mm.npy"), dtype=_dtype)

    rng = numpy.random.default_rng(42)
    sigma = numpy.where(q < 0, rng.choice([3.0, 3.15, 3.3], len(q)), 1.0)
    epsilon = numpy.where(q < 0, rng.choice([2.0e-4, 2.5e-4, 3.0e-4], len(q)), 0.0)
    sigma_mm = torch.tensor(sigma, dtype=_dtype)
    epsilon_mm = torch.tensor(epsilon, dtype=_dtype)

    return atomic_numbers, charges_mm, xyz_qm, xyz_mm, sigma_mm, epsilon_mm


@pytest.mark.parametrize("alpha_mode", ["fixed", "flexible"])
def test_emle_dispersion_model_energy(alpha_mode, dispersion_model):
    """
    Check that dispersion parameters in the model file change neither the
    energies nor the gradients, and that a model without them has the same
    parameters and buffers as before.
    """
    atomic_numbers, charges_mm, xyz_qm, xyz_mm = _lj_system()[:4]
    xyz_qm.requires_grad_(True)
    xyz_mm.requires_grad_(True)

    kwargs = dict(alpha_mode=alpha_mode, device=torch.device("cpu"))
    kwargs["dtype"] = torch.float64
    reference = EMLE(**kwargs)
    model = EMLE(model=dispersion_model[0], **kwargs)

    def run(m):
        energy = m(atomic_numbers, charges_mm, xyz_qm, xyz_mm)
        return (energy,) + torch.autograd.grad(energy.sum(), (xyz_qm, xyz_mm))

    expected = run(reference)
    assert expected[0].shape == (2, 1)
    for a, b in zip(run(model), expected):
        assert torch.equal(a, b)

    # The dispersion parameters are the only difference between the models.
    names = [
        "c6_Z",
        "ref_values_c6",
        "ref_values_sigma_scale",
        "_ref_mean_c6",
        "_c_c6",
        "_ref_mean_sigma_scale",
        "_c_sigma_scale",
    ]
    keys = set(reference.state_dict().keys())
    assert not any("c6" in k or "sigma_scale" in k for k in keys)
    assert set(model.state_dict().keys()) - keys == {"_emle_base." + n for n in names}
    assert len(list(model.parameters())) == len(list(reference.parameters())) + 3


def test_emle_dispersion_parameters(dispersion_model):
    """
    Check the dispersion parameters predicted by the base model against
    separate GPR evaluations, for a zero-padded batch.
    """
    atomic_numbers, xyz_qm = _padded_qm_batch()
    mask = atomic_numbers > 0
    q_total = torch.zeros(2, dtype=torch.float64)

    kwargs = dict(device=torch.device("cpu"), dtype=torch.float64)
    base = EMLE(model=dispersion_model[0], **kwargs)._emle_base

    c6, sigma_scale = base.get_dispersion_parameters(atomic_numbers, xyz_qm)
    assert c6.shape == atomic_numbers.shape
    assert sigma_scale.shape == atomic_numbers.shape

    # Evaluate the two GPR models one at a time.
    species_id = base._species_map[atomic_numbers]
    aev = base._emle_aev_computer(species_id, xyz_qm)
    gpr_c6 = base._gpr(aev, base._ref_mean_c6, base._c_c6, species_id)
    gpr_sigma_scale = base._gpr(
        aev, base._ref_mean_sigma_scale, base._c_sigma_scale, species_id
    )
    c6_ref = base.c6_Z[species_id] * gpr_c6**2 * mask
    assert torch.allclose(c6, c6_ref, rtol=1e-12, atol=1e-12)
    assert torch.allclose(sigma_scale, gpr_sigma_scale * mask, rtol=1e-12, atol=1e-12)
    assert torch.all(c6[mask] > 0)
    assert torch.all(c6[~mask] == 0)
    assert torch.all(sigma_scale[~mask] == 0)
    assert not torch.allclose(sigma_scale[mask], torch.ones_like(sigma_scale[mask]))

    # The parameters are also available together with the other properties.
    expected = base(atomic_numbers, xyz_qm, q_total)
    result = base._forward(atomic_numbers, xyz_qm, q_total, True)
    for a, b in zip(result, expected + (c6, sigma_scale)):
        assert torch.allclose(a, b, rtol=1e-12, atol=1e-12)
    assert base._forward(atomic_numbers, xyz_qm, q_total, False)[4] is None

    # The parameters are differentiable with respect to the model parameters,
    # and the zeros of the padded atoms don't give non-finite gradients in an
    # expression that is singular at zero.
    ratio = c6 / sigma_scale**6
    grads = torch.autograd.grad(
        ratio[mask].sum(), (base.c6_Z, base._c_c6, base._c_sigma_scale)
    )
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)

    # Without reference values the radius scaling factors are exactly one.
    base = EMLE(model=dispersion_model[1], **kwargs)._emle_base
    c6_no_scale, sigma_scale = base.get_dispersion_parameters(atomic_numbers, xyz_qm)
    assert torch.allclose(c6_no_scale, c6, rtol=1e-12, atol=1e-12)
    assert torch.equal(sigma_scale, mask.to(torch.float64))


def test_emle_dispersion_model_composite(
    dispersion_model, atomic_numbers, charges_mm, xyz_qm, xyz_mm
):
    """
    Check that a composite model can use a model file with dispersion
    parameters and be converted to TorchScript.
    """
    reference = ANI2xEMLE()(atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    composite = torch.jit.script(ANI2xEMLE(emle_model=dispersion_model[0]))
    assert torch.allclose(
        composite(atomic_numbers, charges_mm, xyz_qm, xyz_mm), reference
    )



@pytest.mark.parametrize("model_class", ["ANI2xEMLE", "MACEEMLE"])
def test_emle_lj_composite(model_class, dispersion_model):
    """
    Check that a composite model with Lennard-Jones embedding returns the in
    vacuo energy followed by the energy components of its EMLE model, also
    without MM atoms, when only the long-range correction is left, and after
    conversion to TorchScript.
    """
    if model_class == "MACEEMLE":
        pytest.importorskip("mace")
    model_class = {"ANI2xEMLE": ANI2xEMLE, "MACEEMLE": MACEEMLE}[model_class]

    atomic_numbers, charges_mm, xyz_qm, xyz_mm, sigma_mm, epsilon_mm = _lj_system()
    lj_kwargs = dict(
        dispersion_mode="lj",
        lj_cutoff=9.0,
        lj_switch_distance=8.0,
        lj_correction_sigma=[3.15] * 100,
        lj_correction_epsilon=[2.5e-4] * 100,
    )
    cell = 30.0 * torch.eye(3, dtype=torch.float64)
    emle = EMLE(model=dispersion_model[0], dtype=torch.float64, **lj_kwargs)
    composite = model_class(
        emle_model=dispersion_model[0], dtype=torch.float64, emle_kwargs=lj_kwargs
    )
    no_lj = model_class(emle_model=dispersion_model[0], dtype=torch.float64)

    args = (atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    empty = (atomic_numbers, charges_mm[:0], xyz_qm, xyz_mm[:0])
    for m in (composite, torch.jit.script(composite)):
        for inputs, n in ((args, len(sigma_mm)), (empty, 0)):
            kwargs = dict(cell=cell, sigma_mm=sigma_mm[:n], epsilon_mm=epsilon_mm[:n])
            E = m(*inputs, **kwargs)
            assert E.shape == (4, 1)
            assert torch.allclose(E[1:], emle(*inputs, **kwargs), rtol=1e-10)
        assert torch.allclose(E[0], no_lj(*args)[0])
    assert E[3] < 0

def _lj_qm_parameters(model, atomic_numbers, xyz_qm, polar_h=(), fold=1.0):
    """
    The Lennard-Jones parameters of the QM atoms of one system, in Bohr and
    Hartree, evaluated with NumPy from the properties predicted by the base
    model. Each polar hydrogen in 'polar_h', given with the atom it is bonded
    to, keeps the fraction 'fold' of its dispersion coefficient.
    """
    base = model._emle_base
    atomic_numbers = atomic_numbers.unsqueeze(0)
    xyz_qm = xyz_qm.unsqueeze(0)
    q_total = torch.zeros(1, dtype=xyz_qm.dtype)

    moment, sigma_scale = base.get_dispersion_parameters(atomic_numbers, xyz_qm)
    A_thole = base(atomic_numbers, xyz_qm, q_total)[3]
    alpha = base.get_isotropic_polarizabilities_thole(A_thole)
    moment, sigma_scale, alpha = (
        x[0].detach().numpy() for x in (moment, sigma_scale, alpha)
    )

    C6 = 0.5 * moment * alpha
    sqrt_C6 = numpy.sqrt(C6)
    for h, x in polar_h:
        sqrt_C6[x] += (1.0 - fold**0.5) * numpy.sqrt(C6[h])
        sqrt_C6[h] = fold**0.5 * numpy.sqrt(C6[h])
    C6 = sqrt_C6**2
    rmin = 2.0 * 2.54 * alpha ** (1.0 / 7.0) * sigma_scale
    return rmin / 2.0 ** (1.0 / 6.0), C6 / (2.0 * rmin**6)


def _lj_reference(
    sigma_qm,
    epsilon_qm,
    xyz_qm,
    xyz_mm,
    sigma_mm,
    epsilon_mm,
    cutoff=None,
    switch_distance=None,
    cell=None,
    sigma_env=None,
    epsilon_env=None,
):
    """
    The Lennard-Jones energy of one system in Hartree, evaluated with the
    LennardJones module, which is tested on its own. The parameters of the
    QM atoms are in Bohr and Hartree, all other lengths are in Angstrom.
    """
    from emle.models.interactions import LennardJones

    ANGSTROM_TO_BOHR = 1.8897261258369282

    def tensor(x, scale=1.0):
        x = torch.as_tensor(numpy.asarray(x), dtype=torch.float64)
        return (scale * x).unsqueeze(0)

    module = LennardJones(
        cutoff=None if cutoff is None else cutoff * ANGSTROM_TO_BOHR,
        switch_distance=(
            None if switch_distance is None else switch_distance * ANGSTROM_TO_BOHR
        ),
        sigma_env=None if sigma_env is None else tensor(sigma_env, ANGSTROM_TO_BOHR)[0],
        epsilon_env=None if epsilon_env is None else tensor(epsilon_env)[0],
        dtype=torch.float64,
    )
    sigma_qm = tensor(sigma_qm)
    energy = module(
        tensor(xyz_qm, ANGSTROM_TO_BOHR),
        tensor(xyz_mm, ANGSTROM_TO_BOHR),
        sigma_qm,
        tensor(epsilon_qm),
        tensor(sigma_mm, ANGSTROM_TO_BOHR),
        tensor(epsilon_mm),
        torch.ones_like(sigma_qm, dtype=torch.bool),
        None if cell is None else tensor(cell, ANGSTROM_TO_BOHR),
    )

    return energy.item()


@pytest.mark.parametrize("alpha_mode", ["fixed", "flexible"])
def test_emle_lj(alpha_mode, dispersion_model):
    """
    Check the Lennard-Jones energy of the EMLE model against an evaluation
    from the predicted atomic properties, with and without a cutoff, a
    switching function and the long-range correction, for single and
    zero-padded batched inputs, and that the static and induced energies are
    not changed. Also check that it is computed from the re-imaged positions
    when the inputs are pre-processed.
    """
    atomic_numbers, charges_mm, xyz_qm, xyz_mm, sigma_mm, epsilon_mm = _lj_system()
    kwargs = dict(alpha_mode=alpha_mode, device=torch.device("cpu"))
    kwargs["dtype"] = torch.float64

    # Without a dispersion mode, the model returns two components.
    reference = EMLE(model=dispersion_model[0], dispersion_mode=None, **kwargs)
    assert reference._lj is None
    E_ref = reference(atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    assert E_ref.shape == (2, 1)

    # With and without radius scaling factors in the model.
    for path in dispersion_model:
        model = EMLE(model=path, dispersion_mode="lj", **kwargs)
        E = model(
            atomic_numbers,
            charges_mm,
            xyz_qm,
            xyz_mm,
            sigma_mm=sigma_mm,
            epsilon_mm=epsilon_mm,
        )
        assert E.shape == (3, 1)
        assert torch.allclose(E[:2], E_ref, rtol=1e-12, atol=1e-14)
        E_lj = _lj_reference(
            *_lj_qm_parameters(model, atomic_numbers, xyz_qm),
            xyz_qm,
            xyz_mm,
            sigma_mm,
            epsilon_mm,
        )
        assert abs(E[2, 0].item() - E_lj) < 1e-10 * abs(E_lj)

    # The radius scaling factors of the model change the energy.
    model = EMLE(model=dispersion_model[0], dispersion_mode="lj", **kwargs)
    sigma_qm, epsilon_qm = _lj_qm_parameters(model, atomic_numbers, xyz_qm)
    args = (sigma_qm, epsilon_qm, xyz_qm, xyz_mm, sigma_mm, epsilon_mm)
    E_full = _lj_reference(*args)
    assert abs(E_full - E_lj) > 1e-3 * abs(E_lj)

    # A batch of the molecule and a zero-padded fragment of it.
    atomic_numbers_batch, xyz_qm_batch = _padded_qm_batch()
    batch = (
        atomic_numbers_batch,
        charges_mm.repeat(2, 1),
        xyz_qm_batch,
        xyz_mm.repeat(2, 1, 1),
    )
    E = model(
        *batch, sigma_mm=sigma_mm.repeat(2, 1), epsilon_mm=epsilon_mm.repeat(2, 1)
    )
    assert E.shape == (3, 2)
    assert torch.allclose(E[:2], reference(*batch), rtol=1e-12, atol=1e-14)
    assert abs(E[2, 0].item() - E_full) < 1e-10 * abs(E_full)
    E_lj = _lj_reference(
        *_lj_qm_parameters(model, atomic_numbers[:15], xyz_qm[:15]),
        xyz_qm[:15],
        xyz_mm,
        sigma_mm,
        epsilon_mm,
    )
    assert abs(E[2, 1].item() - E_lj) < 1e-10 * abs(E_lj)

    # Cutoff, switching function and long-range correction. The correction
    # is only added if a cell is passed.
    cell = 35.0 * torch.eye(3, dtype=torch.float64)
    inputs = (atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    model = EMLE(
        model=dispersion_model[0],
        dispersion_mode="lj",
        lj_cutoff=6.0,
        lj_switch_distance=4.5,
        lj_correction_sigma=sigma_mm,
        lj_correction_epsilon=epsilon_mm.tolist(),
        **kwargs,
    )
    E_cut = _lj_reference(*args, 6.0, 4.5)
    E_tail = _lj_reference(*args, 6.0, 4.5, cell, sigma_mm, epsilon_mm)
    assert abs(E_cut - E_full) > 1e-4 * abs(E_full)
    assert abs(E_tail - E_cut) > 1e-4 * abs(E_cut)
    E = model(*inputs, sigma_mm=sigma_mm, epsilon_mm=epsilon_mm)
    assert abs(E[2, 0].item() - E_cut) < 1e-10 * abs(E_cut)
    E = model(*inputs, cell=cell, sigma_mm=sigma_mm, epsilon_mm=epsilon_mm)
    assert abs(E[2, 0].item() - E_tail) < 1e-10 * abs(E_tail)
    assert torch.allclose(E[:2], E_ref, rtol=1e-12, atol=1e-14)

    # The correction is independent of the empty local MM list.
    E = model(
        atomic_numbers,
        charges_mm[:0],
        xyz_qm,
        xyz_mm[:0],
        cell=cell,
        sigma_mm=sigma_mm[:0],
        epsilon_mm=epsilon_mm[:0],
    )
    assert E.shape == (3, 1)
    assert torch.all(E[:2] == 0)
    assert E[2, 0].item() == pytest.approx(E_tail - E_cut, rel=1e-10)

    # With pre-processing, the Lennard-Jones energy is computed from the
    # minimum image positions of the MM atoms. Move every second MM atom to
    # another periodic image.
    cell = 60.0 * torch.eye(3, dtype=torch.float64)
    xyz_mm_shifted = xyz_mm.clone()
    xyz_mm_shifted[::2] += cell[0]
    model = EMLE(model=dispersion_model[0], dispersion_mode="lj", cutoff=25.0, **kwargs)
    lj_kwargs = dict(cell=cell, sigma_mm=sigma_mm, epsilon_mm=epsilon_mm)
    E = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm_shifted, **lj_kwargs)
    assert abs(E[2, 0].item() - E_full) > 1e-2 * abs(E_full)
    E = model(
        atomic_numbers,
        charges_mm,
        xyz_qm,
        xyz_mm_shifted,
        preprocess=True,
        **lj_kwargs,
    )
    assert abs(E[2, 0].item() - E_full) < 1e-10 * abs(E_full)


def test_emle_lj_gradients_finite_difference(dispersion_model):
    """
    Check the gradients of the Lennard-Jones energy against central finite
    differences, with a cell, a switching function and the long-range
    correction.
    """
    atomic_numbers, charges_mm, xyz_qm, xyz_mm, sigma_mm, epsilon_mm = _lj_system()
    cell = 35.0 * torch.eye(3, dtype=torch.float64)

    model = EMLE(
        model=dispersion_model[0],
        dispersion_mode="lj",
        lj_cutoff=6.0,
        lj_switch_distance=4.5,
        lj_correction_sigma=sigma_mm,
        lj_correction_epsilon=epsilon_mm,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )

    def energy(xyz_qm, xyz_mm):
        return model(
            atomic_numbers,
            charges_mm,
            xyz_qm,
            xyz_mm,
            cell=cell,
            sigma_mm=sigma_mm,
            epsilon_mm=epsilon_mm,
        )[2].sum()

    # MM atoms with a Lennard-Jones site: the closest to the QM region, one
    # with pairs in the switching region only, and one beyond the cutoff.
    r = torch.cdist(xyz_qm, xyz_mm)
    r_min = torch.where(epsilon_mm > 0, r.min(dim=0).values, torch.inf)
    i_close = int(torch.argmin(r_min))
    i_switch = int(torch.nonzero((r_min > 4.5) & (r_min < 6.0))[0])
    r_min = torch.where(epsilon_mm > 0, r.min(dim=0).values, -torch.inf)
    i_far = int(torch.argmax(r_min))
    assert r_min[i_far] > 6.0

    xyz_qm.requires_grad_(True)
    xyz_mm.requires_grad_(True)
    grad_qm, grad_mm = torch.autograd.grad(energy(xyz_qm, xyz_mm), (xyz_qm, xyz_mm))
    xyz_qm = xyz_qm.detach()
    xyz_mm = xyz_mm.detach()

    assert torch.all(grad_qm.abs().sum(dim=1) > 0)
    assert torch.all(grad_mm[i_far] == 0)
    assert torch.all(grad_mm[epsilon_mm == 0] == 0)

    h = 1e-5
    for i in range(len(atomic_numbers)):
        for k in range(3):
            d = torch.zeros_like(xyz_qm)
            d[i, k] = h
            fd = (energy(xyz_qm + d, xyz_mm) - energy(xyz_qm - d, xyz_mm)) / (2 * h)
            assert torch.isclose(grad_qm[i, k], fd, rtol=1e-5, atol=1e-8)
    for i in (i_close, i_switch):
        for k in range(3):
            d = torch.zeros_like(xyz_mm)
            d[i, k] = h
            fd = (energy(xyz_qm, xyz_mm + d) - energy(xyz_qm, xyz_mm - d)) / (2 * h)
            assert torch.isclose(grad_mm[i, k], fd, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("method", ["electrostatic", "mm"])
def test_emle_lj_conversion(method, dispersion_model):
    """
    Check that a model with Lennard-Jones embedding can be converted to
    TorchScript, saved and loaded, pickled and converted between data types.
    """
    import pickle

    atomic_numbers, charges_mm, xyz_qm, xyz_mm, sigma_mm, epsilon_mm = _lj_system()
    cell = 35.0 * torch.eye(3, dtype=torch.float64)
    n_qm = len(atomic_numbers)

    kwargs = dict(
        method=method,
        dispersion_mode="lj",
        lj_cutoff=6.0,
        lj_switch_distance=4.5,
        lj_correction_sigma=sigma_mm,
        lj_correction_epsilon=epsilon_mm,
    )
    if method == "mm":
        kwargs["mm_charges"] = numpy.linspace(-0.3, 0.3, n_qm)
        kwargs["mm_sigma"] = numpy.linspace(2.5, 3.5, n_qm)
        kwargs["mm_epsilon"] = numpy.linspace(1.0e-4, 3.0e-4, n_qm)
    else:
        kwargs["model"] = dispersion_model[0]
    model = EMLE(device=torch.device("cpu"), dtype=torch.float64, **kwargs)

    def run(m, _dtype=torch.float64):
        x = xyz_qm.to(_dtype).requires_grad_(True)
        y = xyz_mm.to(_dtype).requires_grad_(True)
        energy = m(
            atomic_numbers,
            charges_mm.to(_dtype),
            x,
            y,
            cell=cell.to(_dtype),
            sigma_mm=sigma_mm.to(_dtype),
            epsilon_mm=epsilon_mm.to(_dtype),
        )
        assert energy.shape == (3, 1)
        assert energy.dtype == _dtype
        return (energy,) + torch.autograd.grad(energy.sum(), (x, y))

    expected = run(model)
    assert expected[0][2].abs() > 0

    # TorchScript optimises the graph between calls, so call the scripted
    # model more than once.
    scripted = torch.jit.script(model)
    buffer = io.BytesIO()
    torch.jit.save(scripted, buffer)
    buffer.seek(0)
    loaded = torch.jit.load(buffer)
    for m in (scripted, loaded):
        for _ in range(3):
            for a, b in zip(run(m), expected):
                assert torch.allclose(a, b, rtol=1e-9, atol=1e-12)

    # Pickle.
    unpickled = pickle.loads(pickle.dumps(model))
    for a, b in zip(run(unpickled), expected):
        assert torch.equal(a, b)

    # Data type conversion, including the buffers of the Lennard-Jones module.
    def buffers(m):
        result = [b for b in m._lj.buffers() if b.is_floating_point()]
        if method == "mm":
            result += [m._mm_sigma, m._mm_epsilon]
        return result

    assert not any(k.startswith("_lj") for k, _ in model.named_parameters())
    for m in (model, scripted):
        m.float()
        assert all(b.dtype == torch.float32 for b in buffers(m))
        for a, b in zip(run(m, torch.float32), expected):
            assert torch.allclose(a.double(), b, rtol=1e-3, atol=1e-5)
        m.double()
        assert all(b.dtype == torch.float64 for b in buffers(m))
        for a, b in zip(run(m), expected):
            assert torch.allclose(a, b, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("alpha_mode", ["fixed", "flexible"])
def test_emle_lj_fused_ops(alpha_mode, dispersion_model):
    """
    Check that a TorchScript EMLE model with Lennard-Jones embedding using
    the fused operators gives the same energies and gradients as the
    standard model.
    """
    _require_fused_ops("cpu")
    atomic_numbers, charges_mm, xyz_qm, xyz_mm, sigma_mm, epsilon_mm = _lj_system()
    cell = 35.0 * torch.eye(3, dtype=torch.float64)

    kwargs = dict(
        model=dispersion_model[0],
        alpha_mode=alpha_mode,
        device=torch.device("cpu"),
        dtype=torch.float64,
        dispersion_mode="lj",
        lj_cutoff=6.0,
        lj_switch_distance=4.5,
        lj_correction_sigma=sigma_mm,
        lj_correction_epsilon=epsilon_mm,
    )

    def run(m):
        x = xyz_qm.clone().requires_grad_(True)
        y = xyz_mm.clone().requires_grad_(True)
        energy = m(
            atomic_numbers,
            charges_mm,
            x,
            y,
            cell=cell,
            sigma_mm=sigma_mm,
            epsilon_mm=epsilon_mm,
        )
        return (energy,) + torch.autograd.grad(energy.sum(), (x, y))

    expected = run(EMLE(**kwargs))
    model = torch.jit.script(EMLE(use_fused_ops=True, **kwargs))
    for _ in range(3):
        for a, b in zip(run(model), expected):
            assert torch.allclose(a, b, rtol=1e-8, atol=1e-10)


def test_emle_lj_methods(dispersion_model):
    """
    Check the Lennard-Jones energy for the embedding methods: the 'mm'
    method uses the MM parameters of the QM atoms and needs no dispersion
    parameters in the model, the other methods use the predicted ones.
    """
    atomic_numbers, charges_mm, xyz_qm, xyz_mm, sigma_mm, epsilon_mm = _lj_system()
    inputs = (atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    lj_inputs = dict(sigma_mm=sigma_mm, epsilon_mm=epsilon_mm)
    kwargs = dict(device=torch.device("cpu"), dtype=torch.float64)

    # The 'mm' method, with the default model. Hydrogens have no
    # Lennard-Jones interaction.
    ANGSTROM_TO_BOHR = 1.8897261258369282
    n_qm = len(atomic_numbers)
    mm_charges = numpy.linspace(-0.3, 0.3, n_qm)
    mm_sigma = numpy.linspace(2.5, 3.5, n_qm)
    mm_epsilon = numpy.linspace(1.0e-4, 3.0e-4, n_qm)
    mm_epsilon[atomic_numbers.numpy() == 1] = 0.0
    mm_kwargs = dict(method="mm", mm_charges=mm_charges, **kwargs)
    reference = EMLE(**mm_kwargs)
    model = EMLE(
        dispersion_mode="lj",
        mm_sigma=mm_sigma.tolist(),
        mm_epsilon=torch.tensor(mm_epsilon),
        **mm_kwargs,
    )
    assert model._emle_base.c6_Z is None
    x = xyz_qm.clone().requires_grad_(True)
    E = model(atomic_numbers, charges_mm, x, xyz_mm, **lj_inputs)
    assert E.shape == (3, 1)
    assert torch.equal(E[:2], reference(*inputs))
    E_lj_mm = E[2]
    E_lj = _lj_reference(
        mm_sigma * ANGSTROM_TO_BOHR, mm_epsilon, xyz_qm, xyz_mm, sigma_mm, epsilon_mm
    )
    assert abs(E_lj_mm.item() - E_lj) < 1e-12 * abs(E_lj)
    (grad_qm,) = torch.autograd.grad(E_lj_mm.sum(), x)
    assert torch.all(grad_qm[atomic_numbers == 1] == 0)
    assert torch.all(grad_qm[atomic_numbers > 1].abs().sum(dim=1) > 0)

    # The other methods use the same predicted parameters.
    E_lj = None
    for method in ["electrostatic", "nonpol", "mechanical"]:
        reference = EMLE(model=dispersion_model[0], method=method, **kwargs)
        model = EMLE(
            model=dispersion_model[0], method=method, dispersion_mode="lj", **kwargs
        )
        E = model(*inputs, **lj_inputs)
        assert E.shape == (3, 1)
        assert torch.allclose(E[:2], reference(*inputs), rtol=1e-12, atol=1e-14)
        if E_lj is None:
            E_lj = E[2]
            assert E_lj.abs() > 0
        assert torch.equal(E[2], E_lj)

    # The dispersion parameters of the model are not used for 'mm'.
    model = EMLE(
        model=dispersion_model[0],
        dispersion_mode="lj",
        mm_sigma=mm_sigma,
        mm_epsilon=mm_epsilon,
        **mm_kwargs,
    )
    E = model(*inputs, **lj_inputs)
    assert torch.equal(E[2], E_lj_mm)
    assert not torch.allclose(E[2], E_lj, rtol=1e-3)


def test_emle_lj_errors(dispersion_model):
    """
    Check that invalid Lennard-Jones options and inputs are rejected.
    """
    import scipy.io

    atomic_numbers, charges_mm, xyz_qm, xyz_mm, sigma_mm, epsilon_mm = _lj_system(
        torch.float32
    )
    inputs = (atomic_numbers, charges_mm, xyz_qm, xyz_mm)
    lj_inputs = dict(sigma_mm=sigma_mm, epsilon_mm=epsilon_mm)
    n_qm = len(atomic_numbers)
    path = dispersion_model[0]

    with pytest.raises(ValueError, match="'dispersion_mode' must be None or 'lj'"):
        EMLE(dispersion_mode="xdm")

    # The model must have dispersion parameters, unless the method is 'mm',
    # and 'c6_Z' and 'c6_ref' must be given together.
    with pytest.raises(ValueError, match="no dispersion parameters"):
        EMLE(dispersion_mode="lj")
    params = scipy.io.loadmat(path, squeeze_me=True)
    params = {k: v for k, v in params.items() if not k.startswith("__")}
    for missing in ("c6_Z", "c6_ref"):
        incomplete = os.path.join(os.path.dirname(path), "incomplete.mat")
        scipy.io.savemat(incomplete, {k: v for k, v in params.items() if k != missing})
        with pytest.raises(ValueError):
            EMLE(model=incomplete)

    # The options are only valid with Lennard-Jones embedding.
    for name, value in [("mm_sigma", numpy.ones(n_qm)), ("lj_cutoff", 12.0)]:
        with pytest.raises(ValueError, match=f"'{name}' requires 'dispersion_mode'"):
            EMLE(model=path, **{name: value})

    # The options of the Lennard-Jones module are validated by it.
    with pytest.raises(ValueError, match="'switch_distance' must be"):
        EMLE(model=path, dispersion_mode="lj", lj_cutoff=12.0, lj_switch_distance=12.0)
    with pytest.raises(ValueError, match="'sigma_env' and 'epsilon_env' require"):
        EMLE(
            model=path,
            dispersion_mode="lj",
            lj_correction_sigma=sigma_mm,
            lj_correction_epsilon=epsilon_mm,
        )

    # The 'mm' method needs the MM parameters of the QM atoms.
    mm = dict(method="mm", mm_charges=numpy.zeros(n_qm), dispersion_mode="lj")
    with pytest.raises(ValueError, match="'mm_sigma' and 'mm_epsilon' must be prov"):
        EMLE(mm_sigma=numpy.ones(n_qm), **mm)
    with pytest.raises(ValueError, match="must have the same length as 'mm_charges'"):
        EMLE(mm_sigma=numpy.ones(n_qm - 1), mm_epsilon=numpy.ones(n_qm), **mm)

    # Inputs of the forward method, in Python and in TorchScript.
    model = EMLE(model=path, dispersion_mode="lj")
    reference = EMLE(model=path)
    base = reference._emle_base
    external_params = {
        "s": torch.ones(1, n_qm),
        "q_core": torch.ones(1, n_qm),
        "q_val": torch.ones(1, n_qm),
        "k_Z": base.k_Z,
        "a_Thole": base.a_Thole,
    }
    for m, r in [
        (model, reference),
        (torch.jit.script(model), torch.jit.script(reference)),
    ]:
        with pytest.raises(Exception, match="'sigma_mm' and 'epsilon_mm' are required"):
            m(*inputs, sigma_mm=sigma_mm)
        with pytest.raises(Exception, match="must have the same shape"):
            m(*inputs, sigma_mm=sigma_mm[:-1], epsilon_mm=epsilon_mm)
        with pytest.raises(Exception, match="'external_params' cannot be used"):
            m(*inputs, external_params=external_params, **lj_inputs)
        with pytest.raises(Exception, match="require 'dispersion_mode' to be 'lj'"):
            r(*inputs, **lj_inputs)


def test_emle_lj_openmm():
    """
    Check the Lennard-Jones energy of the 'mm' method in a periodic box,
    with a switching function and the long-range correction, against OpenMM.
    """
    openmm = pytest.importorskip("openmm")
    from openmm import unit

    HARTREE_TO_KJ_MOL = 2625.4996394798254
    cutoff, switch_distance, box = 12.0, 10.0, 36.0

    # The QM region at the centre of a box of MM atoms on a distorted grid.
    z = numpy.load("tests/input/atomic_numbers.npy")
    xyz_qm = numpy.load("tests/input/xyz_qm.npy")
    xyz_qm = xyz_qm - xyz_qm.mean(axis=0) + 0.5 * box
    rng = numpy.random.default_rng(42)
    grid = (numpy.indices((12, 12, 12)).reshape(3, -1).T + 0.5) * (box / 12)
    xyz_mm = grid + rng.uniform(-0.5, 0.5, grid.shape)
    r = numpy.linalg.norm(xyz_qm[:, None] - xyz_mm[None], axis=-1)
    xyz_mm = xyz_mm[r.min(axis=0) > 2.5]
    n_qm, n_mm = len(z), len(xyz_mm)

    # Lennard-Jones parameters in Angstrom and Hartree. Some atoms of both
    # regions have no Lennard-Jones interaction.
    sigma_qm = rng.uniform(2.5, 3.5, n_qm)
    epsilon_qm = rng.uniform(1.0e-4, 3.0e-4, n_qm)
    epsilon_qm[z == 1] = 0.0
    sigma_mm = rng.choice([1.0, 3.0, 3.2, 3.4], n_mm)
    epsilon_mm = rng.choice([1.5e-4, 2.5e-4], n_mm)
    epsilon_mm[sigma_mm == 1.0] = 0.0

    def openmm_energy(use_correction):
        system = openmm.System()
        system.setDefaultPeriodicBoxVectors(
            *(0.1 * box * numpy.eye(3) * unit.nanometer)
        )
        force = openmm.CustomNonbondedForce(
            "4*epsilon*((sigma/r)^12-(sigma/r)^6);"
            "sigma=0.5*(sigma1+sigma2); epsilon=sqrt(epsilon1*epsilon2)"
        )
        force.addPerParticleParameter("sigma")
        force.addPerParticleParameter("epsilon")
        force.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)
        force.setCutoffDistance(0.1 * cutoff)
        force.setUseSwitchingFunction(True)
        force.setSwitchingDistance(0.1 * switch_distance)
        force.setUseLongRangeCorrection(use_correction)
        for sigma, epsilon in zip(
            numpy.concatenate([sigma_qm, sigma_mm]),
            numpy.concatenate([epsilon_qm, epsilon_mm]),
        ):
            system.addParticle(1.0)
            force.addParticle([0.1 * sigma, epsilon * HARTREE_TO_KJ_MOL])
        force.addInteractionGroup(range(n_qm), range(n_qm, n_qm + n_mm))
        system.addForce(force)
        context = openmm.Context(
            system,
            openmm.VerletIntegrator(0.001),
            openmm.Platform.getPlatformByName("Reference"),
        )
        context.setPositions(0.1 * numpy.concatenate([xyz_qm, xyz_mm]))
        energy = context.getState(getEnergy=True).getPotentialEnergy()
        return energy.value_in_unit(unit.kilojoule_per_mole) / HARTREE_TO_KJ_MOL

    def emle_energy(use_correction):
        kwargs = {}
        if use_correction:
            kwargs["lj_correction_sigma"] = sigma_mm
            kwargs["lj_correction_epsilon"] = epsilon_mm
        model = EMLE(
            method="mm",
            mm_charges=numpy.zeros(n_qm),
            dispersion_mode="lj",
            mm_sigma=sigma_qm,
            mm_epsilon=epsilon_qm,
            lj_cutoff=cutoff,
            lj_switch_distance=switch_distance,
            device=torch.device("cpu"),
            dtype=torch.float64,
            **kwargs,
        )
        energy = model(
            torch.tensor(z, dtype=torch.int64),
            torch.zeros(n_mm, dtype=torch.float64),
            torch.tensor(xyz_qm, dtype=torch.float64),
            torch.tensor(xyz_mm, dtype=torch.float64),
            cell=box * torch.eye(3, dtype=torch.float64),
            sigma_mm=torch.tensor(sigma_mm, dtype=torch.float64),
            epsilon_mm=torch.tensor(epsilon_mm, dtype=torch.float64),
        )
        assert torch.all(energy[:2] == 0)
        return energy[2, 0].item()

    E_pair, E_pair_ref = emle_energy(False), openmm_energy(False)
    assert abs(E_pair - E_pair_ref) < 1e-9 * abs(E_pair_ref)

    # The long-range correction on its own.
    E_tail = emle_energy(True) - E_pair
    E_tail_ref = openmm_energy(True) - E_pair_ref
    assert abs(E_tail_ref) > 1e-3 * abs(E_pair_ref)
    # OpenMM averages the correction over the N (N + 1) / 2 pairs of all N
    # particles including self pairs, which scales it by N / (N + 1).
    n = n_qm + n_mm
    E_tail = E_tail * n / (n + 1)
    assert abs(E_tail - E_tail_ref) < 1e-6 * abs(E_tail_ref)


@pytest.mark.parametrize("fold", [0.0, 0.04])
def test_emle_lj_polar_h_fold(fold, dispersion_model):
    """
    Check the Lennard-Jones energy of a model that moves part of the
    dispersion coefficients of the polar hydrogens to the atoms they are
    bonded to, including the case where the hydrogens are left without a
    Lennard-Jones interaction.
    """
    import pickle

    import scipy.io

    atomic_numbers, charges_mm, xyz_qm, xyz_mm, sigma_mm, epsilon_mm = _lj_system()
    lj_inputs = dict(sigma_mm=sigma_mm, epsilon_mm=epsilon_mm)
    cell = 35.0 * torch.eye(3, dtype=torch.float64)

    # The two N-H groups of the molecule, and all of its bonds.
    polar_h = [(7, 6), (17, 16)]
    r = torch.cdist(xyz_qm, xyz_qm).numpy()
    bonds = [(i, j) for i, j in zip(*numpy.nonzero(r < 1.7)) if i < j]
    assert all(bond in bonds for bond in [(6, 7), (16, 17)])

    params = scipy.io.loadmat(dispersion_model[0], squeeze_me=True)
    params = {k: v for k, v in params.items() if not k.startswith("__")}
    params["polar_h_fold"] = fold
    path = os.path.join(os.path.dirname(dispersion_model[0]), "fold.mat")
    scipy.io.savemat(path, params)

    kwargs = dict(device=torch.device("cpu"), dtype=torch.float64)
    lj_kwargs = dict(
        dispersion_mode="lj",
        lj_cutoff=6.0,
        lj_switch_distance=4.5,
        lj_correction_sigma=sigma_mm,
        lj_correction_epsilon=epsilon_mm,
    )
    model = EMLE(model=path, **lj_kwargs, **kwargs)
    no_fold = EMLE(model=dispersion_model[0], **lj_kwargs, **kwargs)

    def run(m):
        x = xyz_qm.clone().requires_grad_(True)
        y = xyz_mm.clone().requires_grad_(True)
        energy = m(atomic_numbers, charges_mm, x, y, cell=cell, **lj_inputs)
        return (energy,) + torch.autograd.grad(energy[2].sum(), (x, y))

    # The energy and its gradients are finite, and only the Lennard-Jones
    # energy differs from that of the model without the fold.
    with pytest.raises(ValueError, match="requires the QM bonds"):
        run(model)
    model.set_polar_h_bonds(bonds)
    expected = run(model)
    assert all(torch.all(torch.isfinite(x)) for x in expected)
    E_no_fold = run(no_fold)[0]
    assert torch.equal(expected[0][:2], E_no_fold[:2])
    assert not torch.allclose(expected[0][2], E_no_fold[2], rtol=1e-2)

    # Compare with a NumPy evaluation.
    E_lj = _lj_reference(
        *_lj_qm_parameters(model, atomic_numbers, xyz_qm, polar_h, fold),
        xyz_qm,
        xyz_mm,
        sigma_mm,
        epsilon_mm,
        6.0,
        4.5,
        cell,
        sigma_mm,
        epsilon_mm,
    )
    assert abs(expected[0][2, 0].item() - E_lj) < 1e-10 * abs(E_lj)

    # The bonds are kept by TorchScript and pickle.
    buffer = io.BytesIO()
    torch.jit.save(torch.jit.script(model), buffer)
    buffer.seek(0)
    for m in [torch.jit.load(buffer), pickle.loads(pickle.dumps(model))]:
        for a, b in zip(run(m), expected):
            assert torch.allclose(a, b, rtol=1e-9, atol=1e-12)

    # Bonds that have no polar hydrogen leave the energy unchanged.
    model.set_polar_h_bonds([(0, 1)])
    assert torch.allclose(run(model)[0], E_no_fold, rtol=1e-9, atol=1e-12)
