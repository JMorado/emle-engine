import subprocess

import pytest


def start_server(cwd, env=None):
    """
    Start the EMLE server using the environment variables.

    Parameters
    ----------

    cwd : str
        The current working directory.

    env : dict
        The environment variables.

    Returns
    -------

    process : subprocess.Popen
        The EMLE server process object.
    """

    process = subprocess.Popen(
        ["emle-server"],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    return process


@pytest.fixture(scope="session")
def dispersion_model(tmp_path_factory):
    """
    The default model with randomly generated dispersion parameters added:
    'c6_Z', 'c6_ref' and 'sigma_scale_ref'. A second file has no
    'sigma_scale_ref'.
    """
    import numpy
    import scipy.io

    from emle._resources import _fetch_default_model

    params = scipy.io.loadmat(_fetch_default_model(), squeeze_me=True)
    params = {k: v for k, v in params.items() if not k.startswith("__")}

    rng = numpy.random.default_rng(42)
    shape = params["s_ref"].shape
    params["c6_Z"] = rng.uniform(5.0, 15.0, shape[0])
    params["c6_ref"] = rng.uniform(0.8, 1.2, shape)

    directory = tmp_path_factory.mktemp("dispersion_model")
    no_scale = str(directory / "no_scale.mat")
    scipy.io.savemat(no_scale, params)

    params["sigma_scale_ref"] = rng.uniform(0.9, 1.1, shape)
    full = str(directory / "full.mat")
    scipy.io.savemat(full, params)

    return full, no_scale
