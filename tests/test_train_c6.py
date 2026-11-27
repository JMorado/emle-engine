import numpy as np
import pytest
import scipy.io
import torch
from loguru import logger

from emle._resources import _fetch_default_model
from emle.models import EMLE
from emle.train import EMLETrainer
from emle.train._loss import DispersionLoss

# symbols, positions (A), total charge
_MOLECULES = [
    (
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        0,
    ),
    (
        ["N", "H", "H", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [0.6, 0.6, 0.6],
            [-0.6, -0.6, 0.6],
            [-0.6, 0.6, -0.6],
            [0.6, -0.6, -0.6],
        ],
        1,
    ),
    (
        ["C", "H", "H", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [0.63, 0.63, 0.63],
            [-0.63, -0.63, 0.63],
            [-0.63, 0.63, -0.63],
            [0.63, -0.63, -0.63],
        ],
        0,
    ),
]

_Z = {"H": 1, "C": 6, "N": 7, "O": 8}
_S = {"H": 0.3, "C": 0.45, "N": 0.42, "O": 0.4}
_Q_CORE = {"H": 1.0, "C": 4.0, "N": 5.0, "O": 6.0}
_C6 = {"H": 1.5, "C": 9.0, "N": 7.0, "O": 6.0}


@pytest.fixture(scope="module")
def data():
    """
    Synthetic training data for six small molecules: the three molecules
    above and a distorted copy of each.
    """
    rng = np.random.default_rng(42)
    data = {k: [] for k in ("z", "xyz", "s", "q_core", "q_val", "alpha", "c6")}
    q_mol = []
    for distortion in (0.0, 0.05):
        for symbols, xyz, charge in _MOLECULES:
            n = len(symbols)
            xyz = np.array(xyz) + distortion * rng.normal(size=(n, 3))
            q_core = np.array([_Q_CORE[s] for s in symbols])
            q = rng.normal(scale=0.2, size=n)
            q += (charge - q.sum()) / n
            noise = rng.normal(scale=0.2, size=(3, 3))
            data["z"].append(np.array([_Z[s] for s in symbols]))
            data["xyz"].append(xyz)
            data["s"].append(
                np.array([_S[s] for s in symbols]) * rng.uniform(0.95, 1.05, n)
            )
            data["q_core"].append(q_core)
            data["q_val"].append(q - q_core)
            data["alpha"].append(4.0 * n * np.eye(3) + noise + noise.T)
            data["c6"].append(
                np.array([_C6[s] for s in symbols]) * rng.uniform(0.9, 1.1, n)
            )
            q_mol.append(float(charge))
    return data, torch.tensor(q_mol, dtype=torch.float64)


def _load(filename):
    return {
        k: v for k, v in scipy.io.loadmat(filename).items() if not k.startswith("__")
    }


def _padded(arrays, dtype=torch.float64):
    return torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(a, dtype=dtype) for a in arrays], batch_first=True
    )


def _rmse(values, target, mask):
    return np.sqrt(np.mean((values[mask] - target[mask]) ** 2))


def _check_model(filename, plot_filename, emle_base, data):
    """
    Check the dispersion parameters of a trained model and its plot data.
    """
    model = _load(filename)
    assert "c6_Z" in model and "c6_ref" in model
    assert "sigma_scale_ref" not in model
    assert model["c6_ref"].shape == model["s_ref"].shape

    z = _padded(data["z"], torch.int64)
    xyz = _padded(data["xyz"])
    c6 = _padded(data["c6"]).numpy()
    mask = z.numpy() > 0

    # The plot data hold the targets and the predictions of the trained model.
    plot_data = _load(plot_filename)
    np.testing.assert_allclose(plot_data["c6_qm"], c6, rtol=0, atol=1e-12)
    c6_base = emle_base.get_dispersion_parameters(z, xyz)[0].detach().numpy()
    np.testing.assert_allclose(plot_data["c6_emle"], c6_base, rtol=0, atol=1e-12)
    assert np.all(plot_data["c6_emle"][~mask] == 0)

    # Training improves on the initial guess, which predicts ones.
    assert _rmse(plot_data["c6_emle"], c6, mask) < 0.9 * _rmse(
        np.ones_like(c6), c6, mask
    )

    # The model file can be used for Lennard-Jones embedding and gives the
    # same predictions.
    emle = EMLE(
        model=filename,
        dispersion_mode="lj",
        alpha_mode=emle_base._alpha_mode,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    c6_emle, sigma_scale = emle._emle_base.get_dispersion_parameters(z, xyz)
    np.testing.assert_allclose(c6_emle.detach().numpy(), c6_base, rtol=0, atol=1e-6)
    assert torch.all(sigma_scale[z > 0] == 1)

    return model


def test_c6_from_model(data, tmp_path):
    """
    Train the dispersion model on top of a model that has no dispersion
    parameters.
    """
    data, q_mol = data
    c6 = _padded(data["c6"]).numpy()
    mask = c6 > 0
    filename = str(tmp_path / "model.mat")
    plot_filename = str(tmp_path / "plot.mat")
    trainer = EMLETrainer()
    warnings = []
    handler = logger.add(lambda message: warnings.append(message), level="WARNING")
    emle_base = trainer.train(
        z=data["z"],
        xyz=data["xyz"],
        s=data["s"],
        q_mol=q_mol,
        c6=data["c6"],
        epochs=10,
        emle_model=_fetch_default_model(),
        model_filename=filename,
        plot_data_filename=plot_filename,
        device=torch.device("cpu"),
    )
    logger.remove(handler)
    model = _check_model(filename, plot_filename, emle_base, data)
    rmse = _rmse(_load(plot_filename)["c6_emle"], c6, mask)

    # The element scaling factors are trained for the elements of the
    # training set. Sulfur, which has no targets, keeps the initial guess of
    # one, and a warning is logged.
    species = model["species"].squeeze()
    c6_Z = model["c6_Z"].squeeze()
    np.testing.assert_array_equal(species, [1, 6, 7, 8, 16])
    assert np.all(np.abs(c6_Z[:4] - 1) > 0.05)
    assert c6_Z[4] == 1
    assert np.all(model["c6_ref"][4] == 1)
    assert len(warnings) == 1 and "[16]" in warnings[0]

    # The other parameters are those of the starting model.
    ref = _load(_fetch_default_model())
    for key in ("a_QEq", "a_Thole", "s_ref", "chi_ref", "k_Z", "sqrtk_ref", "q_core"):
        np.testing.assert_array_equal(
            model[key].squeeze(), ref[key].squeeze(), err_msg=key
        )

    # Training can be continued from a model with dispersion parameters, and
    # existing radius scaling factors are kept.
    rng = np.random.default_rng(0)
    model["sigma_scale_ref"] = rng.uniform(0.9, 1.1, model["c6_ref"].shape)
    start = str(tmp_path / "start.mat")
    scipy.io.savemat(start, {k: v.squeeze() for k, v in model.items()})
    emle_base = EMLETrainer().train(
        z=data["z"],
        xyz=data["xyz"],
        s=data["s"],
        q_mol=q_mol,
        c6=data["c6"],
        epochs=10,
        emle_model=start,
        model_filename=filename,
        plot_data_filename=plot_filename,
        device=torch.device("cpu"),
    )
    new = _load(filename)
    assert _rmse(_load(plot_filename)["c6_emle"], c6, mask) < rmse
    np.testing.assert_array_equal(new["sigma_scale_ref"], model["sigma_scale_ref"])
    assert not np.array_equal(new["c6_ref"], model["c6_ref"])
    assert "polar_h_fold" not in new and "polar_h_partners" not in new

    # Training the other parameters keeps the dispersion parameters of the
    # starting model, including those of the polar hydrogen redistribution.
    model = dict(new, polar_h_fold=0.05, polar_h_partners=[7, 8])
    scipy.io.savemat(start, {k: np.squeeze(v) for k, v in model.items()})
    EMLETrainer().train(
        z=data["z"],
        xyz=data["xyz"],
        s=data["s"],
        q_mol=q_mol,
        alpha=data["alpha"],
        epochs=2,
        emle_model=start,
        model_filename=filename,
        device=torch.device("cpu"),
    )
    new = _load(filename)
    assert set(new) == set(model)
    assert not np.array_equal(new["k_Z"], model["k_Z"])
    for key in ("c6_Z", "c6_ref", "sigma_scale_ref"):
        np.testing.assert_array_equal(new[key], model[key], err_msg=key)
    assert new["polar_h_fold"].item() == 0.05
    np.testing.assert_array_equal(new["polar_h_partners"].squeeze(), [7, 8])


def test_c6_from_scratch(data, tmp_path):
    """
    Train a model with dispersion parameters from scratch, and check that
    the other parameters do not depend on the presence of the c6 targets.
    """
    data, _ = data
    kwargs = dict(
        z=data["z"],
        xyz=data["xyz"],
        s=data["s"],
        q_core=data["q_core"],
        q_val=data["q_val"],
        alpha=data["alpha"],
        epochs=10,
        device=torch.device("cpu"),
    )
    filename = str(tmp_path / "model.mat")
    plot_filename = str(tmp_path / "plot.mat")
    emle_base = EMLETrainer().train(
        **kwargs,
        c6=data["c6"],
        model_filename=filename,
        plot_data_filename=plot_filename,
    )
    model = _check_model(filename, plot_filename, emle_base, data)

    filename = str(tmp_path / "no_c6.mat")
    plot_filename = str(tmp_path / "no_c6_plot.mat")
    emle_base = EMLETrainer().train(
        **kwargs, model_filename=filename, plot_data_filename=plot_filename
    )
    assert emle_base.c6_Z is None
    ref = _load(filename)
    assert set(model) - set(ref) == {"c6_Z", "c6_ref"}
    for key, value in ref.items():
        np.testing.assert_array_equal(model[key], value, err_msg=key)
    plot_data = _load(plot_filename)
    assert "c6_qm" not in plot_data and "c6_emle" not in plot_data


def test_c6_train_mask(data, tmp_path):
    """
    Only the molecules selected by the training mask are used.
    """
    data, q_mol = data
    train_mask = torch.tensor([True, False, True, True, False, True])
    kwargs = dict(
        epochs=5,
        emle_model=_fetch_default_model(),
        device=torch.device("cpu"),
    )
    filename = str(tmp_path / "model.mat")
    plot_filename = str(tmp_path / "plot.mat")
    EMLETrainer().train(
        z=data["z"],
        xyz=data["xyz"],
        s=data["s"],
        q_mol=q_mol,
        c6=data["c6"],
        train_mask=train_mask,
        model_filename=filename,
        plot_data_filename=plot_filename,
        **kwargs,
    )
    plot_data = _load(plot_filename)
    assert plot_data["c6_qm"].shape == plot_data["c6_emle"].shape == (6, 5)

    subset = {k: [v[i] for i in (0, 2, 3, 5)] for k, v in data.items()}
    ref_filename = str(tmp_path / "ref.mat")
    EMLETrainer().train(
        z=subset["z"],
        xyz=subset["xyz"],
        s=subset["s"],
        q_mol=q_mol[train_mask],
        c6=subset["c6"],
        model_filename=ref_filename,
        **kwargs,
    )
    model = _load(filename)
    ref = _load(ref_filename)
    for key in ("c6_Z", "c6_ref"):
        np.testing.assert_allclose(model[key], ref[key], rtol=0, atol=1e-10)


def test_dispersion_loss(data, tmp_path):
    """
    The loss is the mean squared error over the real atoms plus the
    regularization term.
    """
    data, _ = data
    params = _load(_fetch_default_model())
    rng = np.random.default_rng(1)
    params["c6_Z"] = rng.uniform(5.0, 15.0, params["s_ref"].shape[0])
    params["c6_ref"] = rng.uniform(0.8, 1.2, params["s_ref"].shape)
    filename = str(tmp_path / "model.mat")
    scipy.io.savemat(filename, {k: v.squeeze() for k, v in params.items()})
    emle_base = EMLE(
        model=filename, device=torch.device("cpu"), dtype=torch.float64
    )._emle_base

    z = _padded(data["z"], torch.int64)
    xyz = _padded(data["xyz"])
    target = _padded(data["c6"])
    l2_reg = 0.5
    loss, rmse, max_error = DispersionLoss(emle_base)(z, xyz, target, l2_reg=l2_reg)

    mask = z > 0
    c6 = emle_base.get_dispersion_parameters(z, xyz)[0]
    diff = (c6 - target)[mask].detach().numpy()
    n_ref = params["n_ref"].squeeze()
    total = sum(np.sum((params["c6_ref"][i, :n] - 1) ** 2) for i, n in enumerate(n_ref))
    ref = np.mean(diff**2) + l2_reg * total / np.sum(n_ref)
    assert loss.item() == pytest.approx(ref, rel=1e-12)
    assert rmse.item() == pytest.approx(np.sqrt(np.mean(diff**2)), rel=1e-12)
    assert max_error.item() == pytest.approx(np.max(np.abs(diff)), rel=1e-12)

    # Only the dispersion parameters receive gradients.
    loss.backward()
    names = {
        n
        for n, p in emle_base.named_parameters()
        if p.grad is not None and torch.any(p.grad != 0)
    }
    assert names == {"c6_Z", "ref_values_c6"}


def test_c6_errors(data):
    data, q_mol = data

    # The total charges are needed when there are no QEq data.
    with pytest.raises(ValueError, match="q_mol"):
        EMLETrainer().train(
            z=data["z"],
            xyz=data["xyz"],
            s=data["s"],
            c6=data["c6"],
            emle_model=_fetch_default_model(),
            device=torch.device("cpu"),
        )

    # Training from scratch still needs the QEq and Thole data.
    with pytest.raises(ValueError, match="from scratch"):
        EMLETrainer().train(
            z=data["z"],
            xyz=data["xyz"],
            s=data["s"],
            c6=data["c6"],
            device=torch.device("cpu"),
        )

    # There must be one finite target for each atom.
    kwargs = dict(
        z=data["z"],
        xyz=data["xyz"],
        s=data["s"],
        q_mol=q_mol,
        emle_model=_fetch_default_model(),
        device=torch.device("cpu"),
    )
    with pytest.raises(ValueError, match="one value for each atom"):
        EMLETrainer().train(c6=[x[:-1] for x in data["c6"]], **kwargs)
    c6 = [x.copy() for x in data["c6"]]
    c6[0][0] = np.nan
    with pytest.raises(ValueError, match="c6 must be finite"):
        EMLETrainer().train(c6=c6, **kwargs)
