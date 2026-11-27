import io
import math

import numpy
import pytest
import torch

from emle.models.interactions import LennardJones

ANGSTROM_TO_BOHR = 1.8897261258369282


def switch_reference(r, cutoff, switch_distance):
    """
    Value of the switching function at a distance, or of a step at the
    cutoff if there is no switching distance.
    """
    if cutoff is None:
        return 1.0
    if switch_distance is None:
        return 1.0 if r < cutoff else 0.0
    if r <= switch_distance:
        return 1.0
    if r >= cutoff:
        return 0.0
    x = (r - switch_distance) / (cutoff - switch_distance)
    return 1.0 - x**3 * (6.0 * x**2 - 15.0 * x + 10.0)


def pair_reference(system, cutoff=None, switch_distance=None):
    """
    Lennard-Jones energy of each batch member from an explicit loop over the
    QM/MM pairs.
    """
    xyz_qm, xyz_mm, sigma_qm, epsilon_qm, sigma_mm, epsilon_mm, mask = [
        x.detach().double().numpy() for x in system
    ]
    energy = numpy.zeros(len(xyz_qm))
    for b in range(xyz_qm.shape[0]):
        for i in range(xyz_qm.shape[1]):
            if not mask[b, i] or epsilon_qm[b, i] <= 0:
                continue
            for j in range(xyz_mm.shape[1]):
                if epsilon_mm[b, j] <= 0:
                    continue
                r = math.sqrt(sum((xyz_qm[b, i] - xyz_mm[b, j]) ** 2))
                sigma = 0.5 * (sigma_qm[b, i] + sigma_mm[b, j])
                epsilon = math.sqrt(epsilon_qm[b, i] * epsilon_mm[b, j])
                energy[b] += (
                    4.0
                    * epsilon
                    * ((sigma / r) ** 12 - (sigma / r) ** 6)
                    * switch_reference(r, cutoff, switch_distance)
                )
    return energy


def tail_reference(system, sigma_env, epsilon_env, cell, cutoff, switch_distance):
    """
    Long-range correction of each batch member from an explicit loop over
    the QM atoms and all atoms of the environment, with the radial integrals
    from an adaptive quadrature.
    """
    from scipy.integrate import quad

    _, _, sigma_qm, epsilon_qm, _, _, mask = [
        x.detach().double().numpy() for x in system
    ]

    integral6 = 1.0 / (3.0 * cutoff**3)
    integral12 = 1.0 / (9.0 * cutoff**9)
    if switch_distance is not None:
        for power in (4, 10):
            value = quad(
                lambda r: (
                    (1.0 - switch_reference(r, cutoff, switch_distance)) * r**-power
                ),
                switch_distance,
                cutoff,
                epsabs=0.0,
                epsrel=1e-13,
            )[0]
            if power == 4:
                integral6 += value
            else:
                integral12 += value

    energy = numpy.zeros(len(sigma_qm))
    for b in range(sigma_qm.shape[0]):
        volume = abs(numpy.linalg.det(cell[b].double().numpy()))
        for i in range(sigma_qm.shape[1]):
            if not mask[b, i]:
                continue
            for s, e in zip(sigma_env, epsilon_env):
                sigma = 0.5 * (sigma_qm[b, i] + s)
                epsilon = math.sqrt(epsilon_qm[b, i] * e)
                energy[b] += epsilon * (sigma**12 * integral12 - sigma**6 * integral6)
        energy[b] *= 16.0 * math.pi / volume
    return energy


@pytest.fixture(scope="module")
def system():
    """
    A batch of a molecule and a zero-padded fragment of it in a solvent,
    with synthetic Lennard-Jones parameters, in atomic units.
    """
    z = numpy.load("tests/input/atomic_numbers.npy")
    xyz_qm = numpy.load("tests/input/xyz_qm.npy") * ANGSTROM_TO_BOHR
    xyz_mm = numpy.load("tests/input/xyz_mm.npy") * ANGSTROM_TO_BOHR

    generator = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.rand(*shape, generator=generator, dtype=torch.float64)

    atomic_numbers = torch.tensor(numpy.stack([z, z]), dtype=torch.int64)
    atomic_numbers[1, 15:] = 0
    mask = atomic_numbers > 0

    xyz_qm = torch.tensor(numpy.stack([xyz_qm, xyz_qm]), dtype=torch.float64)
    xyz_qm[1, 15:] = 0.0
    xyz_mm = torch.tensor(numpy.stack([xyz_mm, xyz_mm]), dtype=torch.float64)
    xyz_mm[1] += 0.1 * rand(xyz_mm.shape[1:])

    sigma_qm = (2.0 + 1.5 * rand(mask.shape)) * ANGSTROM_TO_BOHR * mask
    epsilon_qm = (1e-5 + 5e-4 * rand(mask.shape)) * mask

    # Every third MM atom carries Lennard-Jones parameters.
    n_mm = xyz_mm.shape[1]
    sigma_mm = (2.5 + rand(2, n_mm)) * ANGSTROM_TO_BOHR
    epsilon_mm = 1e-4 + 3e-4 * rand(2, n_mm)
    epsilon_mm[:, torch.arange(n_mm) % 3 != 0] = 0.0

    return xyz_qm, xyz_mm, sigma_qm, epsilon_qm, sigma_mm, epsilon_mm, mask


@pytest.fixture(scope="module")
def environment():
    """
    Lennard-Jones parameters of the atoms of a solvent with two atom types
    and sites without parameters, in atomic units.
    """
    sigma = numpy.tile([3.15, 0.0, 0.0, 3.4, 3.4], 200) * ANGSTROM_TO_BOHR
    epsilon = numpy.tile([2.4e-4, 0.0, 0.0, 1.4e-4, 1.4e-4], 200)
    return sigma, epsilon


@pytest.mark.parametrize(
    "cutoff, switch_distance", [(None, None), (12.0, None), (12.0, 10.0)]
)
def test_pair_energy(system, cutoff, switch_distance):
    """
    Check the pair energy of a zero-padded batch against an explicit loop.
    """
    if cutoff is not None:
        cutoff *= ANGSTROM_TO_BOHR
    if switch_distance is not None:
        switch_distance *= ANGSTROM_TO_BOHR

    module = LennardJones(
        cutoff=cutoff, switch_distance=switch_distance, dtype=torch.float64
    )

    energy_ref = pair_reference(system, cutoff, switch_distance)

    energy = module(*system)
    assert energy.shape == (2,)
    assert energy.dtype == torch.float64
    assert numpy.allclose(energy.numpy(), energy_ref, rtol=1e-12, atol=1e-12)

    # A cell on its own does not add a long-range correction.
    cell = 60.0 * torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
    assert torch.equal(module(*system, cell), energy)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_padding(system, environment, dtype):
    """
    Check that padded QM atoms and MM atoms without Lennard-Jones parameters
    do not change the energy and give finite gradients, wherever they are.
    """
    cutoff = 12.0 * ANGSTROM_TO_BOHR
    switch_distance = 10.0 * ANGSTROM_TO_BOHR
    rtol = 1e-12 if dtype == torch.float64 else 1e-5

    xyz_qm, xyz_mm, sigma_qm, epsilon_qm, sigma_mm, epsilon_mm, mask = [
        x.to(dtype) if x.is_floating_point() else x for x in system
    ]
    cell = 60.0 * torch.eye(3, dtype=dtype).repeat(2, 1, 1)

    # Padded QM atoms carry parameters, so that only the mask excludes them.
    sigma_qm = torch.where(mask, sigma_qm, torch.full_like(sigma_qm, 6.0))
    epsilon_qm = torch.where(mask, epsilon_qm, torch.full_like(epsilon_qm, 1e-4))

    # Add MM sites with a zero epsilon at the origin, where the padded QM
    # atoms are, and on top of QM atoms.
    extra = torch.zeros(2, 4, 3, dtype=dtype)
    extra[:, 1] = xyz_qm[:, 0]
    extra[:, 2] = xyz_qm[:, 7]
    xyz_mm_pad = torch.cat((xyz_mm, extra), dim=1)
    sigma_mm_pad = torch.cat((sigma_mm, torch.zeros(2, 4, dtype=dtype)), dim=1)
    sigma_mm_pad[:, -1] = 6.0
    epsilon_mm_pad = torch.cat((epsilon_mm, torch.zeros(2, 4, dtype=dtype)), dim=1)

    for use_cell in [False, True]:
        if use_cell:
            module = LennardJones(cutoff, switch_distance, *environment, dtype=dtype)
        else:
            module = LennardJones(dtype=dtype)

        # The energy of the molecules without any padding.
        energy_ref = []
        for b, n_qm in enumerate([22, 15]):
            keep = epsilon_mm[b] > 0
            energy_ref.append(
                module(
                    xyz_qm[b : b + 1, :n_qm],
                    xyz_mm[b : b + 1, keep],
                    sigma_qm[b : b + 1, :n_qm],
                    epsilon_qm[b : b + 1, :n_qm],
                    sigma_mm[b : b + 1, keep],
                    epsilon_mm[b : b + 1, keep],
                    mask[b : b + 1, :n_qm],
                    cell[b : b + 1] if use_cell else None,
                )
            )
        energy_ref = torch.cat(energy_ref)

        inputs = [
            x.clone().requires_grad_(True)
            for x in (
                xyz_qm,
                xyz_mm_pad,
                sigma_qm,
                epsilon_qm,
                sigma_mm_pad,
                epsilon_mm_pad,
            )
        ]
        energy = module(*inputs, mask, cell if use_cell else None)
        assert energy.dtype == dtype
        assert torch.allclose(energy, energy_ref, rtol=rtol, atol=0.0)

        # Padded atoms and sites without parameters have zero gradients.
        gradients = torch.autograd.grad(energy.sum(), inputs)
        assert all(torch.all(torch.isfinite(g)) for g in gradients)
        for i in [0, 2, 3]:
            assert torch.all(gradients[i][~mask] == 0)
        for i in [1, 4, 5]:
            assert torch.all(gradients[i][:, -4:] == 0)
        assert torch.all(gradients[0][mask].abs().sum(-1) > 0)


def test_zero_epsilon(system, environment):
    """
    Check that a QM atom with a zero epsilon does not contribute to the pair
    energy and the long-range correction, and that its gradients are zero.
    """
    cutoff = 12.0 * ANGSTROM_TO_BOHR
    switch_distance = 10.0 * ANGSTROM_TO_BOHR
    module = LennardJones(cutoff, switch_distance, *environment, dtype=torch.float64)

    xyz_qm, xyz_mm, sigma_qm, epsilon_qm, sigma_mm, epsilon_mm, mask = [
        x[:1].clone() for x in system
    ]
    cell = 60.0 * torch.eye(3, dtype=torch.float64).unsqueeze(0)

    # Atoms 3 and 11 have a zero epsilon.
    zero = torch.zeros(22, dtype=torch.bool)
    zero[[3, 11]] = True
    epsilon_qm[:, zero] = 0.0

    def evaluate(keep, epsilon_qm):
        inputs = [
            x.clone().requires_grad_(True)
            for x in (
                xyz_qm[:, keep],
                xyz_mm,
                sigma_qm[:, keep],
                epsilon_qm[:, keep],
                sigma_mm,
                epsilon_mm,
            )
        ]
        energy = module(*inputs, mask[:, keep], cell)
        return energy, torch.autograd.grad(energy.sum(), inputs)

    energy, gradients = evaluate(torch.ones(22, dtype=torch.bool), epsilon_qm)
    energy_ref, gradients_ref = evaluate(~zero, epsilon_qm)
    assert torch.allclose(energy, energy_ref, rtol=1e-10, atol=0.0)
    for i in range(6):
        assert torch.all(torch.isfinite(gradients[i]))
        if i in [0, 2, 3]:
            assert torch.all(gradients[i][:, zero] == 0)
            gradient = gradients[i][:, ~zero]
        else:
            gradient = gradients[i]
        scale = gradients_ref[i].abs().max()
        assert torch.allclose(
            gradient, gradients_ref[i], rtol=1e-10, atol=1e-10 * scale
        )

    # A sigma that is not a number is ignored for sites with a zero epsilon,
    # while an epsilon that is not a number gives an energy that is not one.
    def run(sigma_qm, epsilon_qm, sigma_mm, epsilon_mm):
        return module(
            xyz_qm, xyz_mm, sigma_qm, epsilon_qm, sigma_mm, epsilon_mm, mask, cell
        )

    sigma_qm_bad = sigma_qm.clone()
    sigma_qm_bad[:, 3] = float("nan")
    sigma_mm_bad = sigma_mm.clone()
    sigma_mm_bad[epsilon_mm == 0] = float("inf")
    assert torch.equal(run(sigma_qm_bad, epsilon_qm, sigma_mm_bad, epsilon_mm), energy)
    epsilon_qm_bad = epsilon_qm.clone()
    epsilon_qm_bad[:, 5] = float("nan")
    assert torch.isnan(run(sigma_qm, epsilon_qm_bad, sigma_mm, epsilon_mm))
    epsilon_mm_bad = epsilon_mm.clone()
    epsilon_mm_bad[:, 0] = float("nan")
    assert torch.isnan(run(sigma_qm, epsilon_qm, sigma_mm, epsilon_mm_bad))


@pytest.mark.parametrize("switch_distance", [10.0, None])
def test_long_range_correction(system, environment, switch_distance):
    """
    Check the long-range correction against an explicit sum over the
    environment, and the conditions under which it is added.
    """
    cutoff = 12.0 * ANGSTROM_TO_BOHR
    if switch_distance is not None:
        switch_distance *= ANGSTROM_TO_BOHR
    sigma_env, epsilon_env = environment

    module = LennardJones(
        cutoff, switch_distance, sigma_env, epsilon_env, dtype=torch.float64
    )
    module_pair = LennardJones(cutoff, switch_distance, dtype=torch.float64)

    # The environment is reduced to its atom types.
    assert module._sigma_env.shape == (2,)
    assert torch.equal(
        module._count_env, torch.tensor([200.0, 400.0], dtype=torch.float64)
    )
    assert module_pair._sigma_env.shape == (0,)

    # A triclinic cell and a cubic one.
    cell = torch.tensor(
        [
            [[60.0, 0.0, 0.0], [5.0, 55.0, 0.0], [-3.0, 4.0, 50.0]],
            [[70.0, 0.0, 0.0], [0.0, 70.0, 0.0], [0.0, 0.0, 70.0]],
        ],
        dtype=torch.float64,
    )

    energy_pair = module_pair(*system, cell)
    energy = module(*system, cell)
    tail = energy - energy_pair

    tail_ref = tail_reference(
        system, sigma_env, epsilon_env, cell, cutoff, switch_distance
    )
    assert numpy.all(tail_ref < 0)
    assert numpy.allclose(tail.numpy(), tail_ref, rtol=1e-10, atol=0.0)

    # The correction is inversely proportional to the volume, whatever the
    # handedness of the cell.
    for factor in [2.0, -2.0]:
        tail_scaled = module(*system, factor * cell) - energy_pair
        assert torch.allclose(tail_scaled, tail / 8.0, rtol=1e-10, atol=0.0)

    # No correction without a cell, or with a singular one, e.g. the near-zero
    # cell of a system that isn't periodic.
    assert torch.equal(module(*system), energy_pair)
    singular = cell.clone()
    singular[0] = 1e-30 * cell[0]
    singular[1, 2] = singular[1, 0] + singular[1, 1]
    energy_singular = module(*system, singular)
    assert torch.equal(energy_singular, energy_pair)

    # The derivative with respect to the cell is that of the inverse volume.
    cell_grad = cell.clone().requires_grad_(True)
    difference = module(*system, cell_grad) - module_pair(*system, cell_grad)
    (gradient,) = torch.autograd.grad(difference.sum(), cell_grad)
    gradient_ref = -tail.reshape(2, 1, 1) * torch.linalg.inv(cell).transpose(1, 2)
    assert torch.allclose(gradient, gradient_ref, rtol=1e-10, atol=1e-20)


def test_torchscript_and_dtype(system, environment):
    """
    Check that the module can be converted to TorchScript, saved and loaded,
    and converted between data types.
    """
    cutoff = 12.0 * ANGSTROM_TO_BOHR
    switch_distance = 10.0 * ANGSTROM_TO_BOHR
    cell = 60.0 * torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)

    buffers = ["_sigma_env", "_epsilon_env", "_count_env"]

    for args in [
        (),
        (cutoff,),
        (cutoff, switch_distance),
        (cutoff, switch_distance, *environment),
    ]:
        module = LennardJones(*args, dtype=torch.float64)

        # The module holds no parameters.
        assert len(list(module.parameters())) == 0
        assert sorted(module.state_dict().keys()) == sorted(buffers)

        energy = module(*system, cell)

        scripted = torch.jit.script(module)
        assert torch.equal(scripted(*system, cell), energy)
        assert torch.equal(scripted(*system), module(*system))

        buffer = io.BytesIO()
        torch.jit.save(scripted, buffer)
        buffer.seek(0)
        loaded = torch.jit.load(buffer)
        assert torch.equal(loaded(*system, cell), energy)

        # Single precision.
        system32 = [x.float() if x.is_floating_point() else x for x in system]
        for converted in [module.float(), scripted.float()]:
            for name in buffers:
                assert getattr(converted, name).dtype == torch.float32
            energy32 = converted(*system32, cell.float())
            assert energy32.dtype == torch.float32
            assert torch.allclose(energy32.double(), energy, rtol=1e-4, atol=0.0)

        # Back to double precision.
        for converted in [module.double(), module.float().to(torch.float64)]:
            for name in buffers:
                assert getattr(converted, name).dtype == torch.float64
            assert torch.allclose(converted(*system, cell), energy, rtol=1e-6, atol=0.0)

    # The data type of the buffers is set by the constructor.
    module = LennardJones(cutoff, None, *environment, dtype=torch.float32)
    for name in buffers:
        assert getattr(module, name).dtype == torch.float32
    module = LennardJones(
        cutoff,
        None,
        torch.tensor(environment[0]),
        list(environment[1]),
    )
    for name in buffers:
        assert getattr(module, name).dtype == torch.get_default_dtype()
    assert module._sigma_env.shape == (2,)

    # Lists are stored in the requested precision.
    module = LennardJones(cutoff, None, *environment, dtype=torch.float64)
    module_list = LennardJones(
        cutoff, None, *[x.tolist() for x in environment], dtype=torch.float64
    )
    for name in buffers:
        assert torch.equal(getattr(module_list, name), getattr(module, name))

    # The energy has the data type of the input, whatever that of the module.
    system32 = [x.float() if x.is_floating_point() else x for x in system]
    for use_cell in [False, True]:
        energy = module(*system, cell if use_cell else None)
        energy32 = module(*system32, cell.float() if use_cell else None)
        assert energy32.dtype == torch.float32
        assert torch.allclose(energy32.double(), energy, rtol=1e-4, atol=0.0)
        energy64 = module.float()(*system, cell if use_cell else None)
        assert energy64.dtype == torch.float64
        assert torch.allclose(energy64, energy, rtol=1e-6, atol=0.0)
        module.double()


def test_errors(environment):
    """
    Check that invalid options are rejected.
    """
    sigma_env, epsilon_env = environment

    with pytest.raises(ValueError, match="'cutoff' must be positive"):
        LennardJones(cutoff=0.0)
    with pytest.raises(ValueError, match="'switch_distance' requires 'cutoff'"):
        LennardJones(switch_distance=18.0)
    for switch_distance in [0.0, 20.0]:
        with pytest.raises(ValueError, match="less than 'cutoff'"):
            LennardJones(cutoff=20.0, switch_distance=switch_distance)
    with pytest.raises(ValueError, match="must be specified together"):
        LennardJones(cutoff=20.0, sigma_env=sigma_env)
    with pytest.raises(ValueError, match="require 'cutoff'"):
        LennardJones(sigma_env=sigma_env, epsilon_env=epsilon_env)
    with pytest.raises(ValueError, match="one-dimensional"):
        LennardJones(cutoff=20.0, sigma_env=sigma_env, epsilon_env=epsilon_env[:-1])
    with pytest.raises(ValueError, match="must not be negative"):
        LennardJones(cutoff=20.0, sigma_env=sigma_env, epsilon_env=-epsilon_env)
