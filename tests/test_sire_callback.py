import numpy
import pytest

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
