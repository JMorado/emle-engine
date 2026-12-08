.. _ref_dynamics:

========
Dynamics
========

Sander
======

This implementation works by reusing the existing interface between
`sander <https://ambermd.org/AmberTools.php>`__ and
`ORCA <https://orcaforum.kofo.mpg.de/index.php>`__, meaning
that no modifications to ``sander`` are needed.

To run, just start an ``emle-server`` background process running:

.. code-block:: bash

    emle-server > server_log.txt 2>&1 &

.. note::

   Here we also redirect all server output to a log file, ``server_log.txt``.

Then, launch ``sander`` as normal, e.g.:

.. code-block:: bash

    sander -O -i md.in -o md.out -p prmtop -c inpcrd -r md.rst -ref inpcrd

This assumes that you are using the external ORCA interface in your ``md.in``
file, e.g. something like:

.. code-block:: text

    &qmmm
      qmmask=':1-3',
      qmcharge=0,
      qm_theory='EXTERN',
      qmcut=12,
      qm_ewald=0
    /
    &orc
      method='BLYP',
      basis='6-31G*',
      num_threads=4
    /

.. note::

    The ORCA settings used here are irrelevant, as the ORCA calculation is not
    actually performed. We provide a fake ``orca`` executable that intercepts
    the call from ``sander`` and sends it to the ``emle-server`` for calculation.

When the simulation is complete, you can then stop the ``emle-server`` process
by running ``emle-stop`` in the same working directory.

A demo showing how to use ``emle-engine`` to perform ML/MM simulations of
alanine-dipeptide in water using ``sander`` can be found
`here <https://github.com/chemle/emle-engine/tree/main/demo>`__.

Using and configuring the calculation server
--------------------------------------------

To start an EMLE calculation server:

.. code-block:: bash

    emle-server

For usage information, run:

.. code-block:: bash

    emle-server --help

.. note::

    By default, an ``emle_settings.yaml`` file will be written to the working
    directory. This contains the settings used to configure the server and can
    be used to re-run an existing simulation using the ``--config`` option, or
    the ``EMLE_CONFIG`` envirionment variable. Additional ``emle_pid.txt`` and
    ``emle_port.txt`` files contain the process ID and port of the server.

To launch a client to send a job to the server:

.. code-block:: bash

    orca orca_input

where ``orca_input`` is the path to a fully specified `ORCA <https://www.faccts.de/orca/>`__
input file. When using ``sander``, the ``orca`` executable will be called when
performing QM/MM, i.e. we are using a *fake* ORCA executable as the QM backend.
The QM charge and spin multiplicity of each step are taken from the ``*xyzfile``
line of the ORCA input that ``sander`` writes.

The server and client communicate via a TCP/IP connection, so shuld both connect
to the same host and port. These can be specified in a script using the
environment variables ``EMLE_HOST`` and ``EMLE_PORT``. If not specified, then the
same default values will be used for both the client and server.

To stop a running server, use:

.. code-block:: bash

    emle-stop

If run in the same working directory as the server was launched from, then this
will use the ``emle_pid.txt`` file to find the process ID of the server to stop.
If no ``emle_pid.txt`` file is found, then all ``emle-server`` processes will be
terminated.

Backends
--------

The embedding method relies on in vacuo energies and gradients, to which
corrections are added based on the predictions of the embedding model. We
provide support for many :ref:`backends <ref-backends>` and it should be
easy for users to add their own. The backend used can be specified using the
``EMLE_BACKEND`` environment variable, or the ``--backend`` command-line
argument when launching the server, e.g:

.. code-block:: bash

    emle-server --backend mace

.. note::

    The default backend is ``torchani``.

When using the ``orca`` backend, you will also need to specify the path to the
*real* ``orca`` executable using the ``EMLE_ORCA_PATH`` environment variable, or
the ``--orca-path`` command-line argument when launching the server. The input
for ``orca`` will be taken from the ``&orc`` block in the ``sander`` input file,
so use this to specify the method, etc.

When using ``deepmd`` as the backend you will also need to specify a model file
to use. This can be passed with the ``--deepmd-model`` command-line argument, or
using the ``EMLE_DEEPMD_MODEL`` environment variable. This can be a single file,
or a set of model files specified using wildcards, or as a comma-separated list.
When multiple files are specified, energies and gradients will be averaged over
the models. The model files need to be visible to the ``emle-server``, so we
recommend the use of absolute paths.

When using ``aimnet2`` as the backend you can choose the model with the
``--aimnet2-model`` command-line argument, or using the ``EMLE_AIMNET2_MODEL``
environment variable. This can be a model name from the
`aimnet <https://github.com/isayevlab/aimnetcentral>`__ model registry, or the
path to a model file. The default is ``aimnet2``. Model files are downloaded
on first use. Spin multiplicities other than 1 need an open-shell model, e.g.
``aimnet2-nse``.

When using ``omnip2x`` as the backend, the official
`OMNI-P2x <https://github.com/dralgroup/omni-p2x>`__ models are downloaded on
first use. Other OMNI-P2x model files, e.g. models fine-tuned with MLatom, can be
passed with the ``--omnip2x-model`` command-line argument, or using the
``EMLE_OMNIP2X_MODEL`` environment variable, in the same way as DeePMD model
files. Energies and gradients are averaged over the models. The electronic state
is chosen with ``--electronic-state`` or ``EMLE_ELECTRONIC_STATE`` (default 0, the
ground state). For excited states, pass an EMLE model trained for that state
with ``--model``. MLatom's fragment correction for excited states is not
supported.

Models without a charge, spin or electronic state input, e.g. ``deepmd``,
``mace``, ``sander`` or an external backend, are assumed to be trained for a
neutral singlet ground state, and other values raise an error. If the model was
trained for other values, declare them with the ``--model-charges``,
``--model-mults`` and ``--model-states`` command-line arguments, or as
comma-separated lists using the ``EMLE_MODEL_CHARGES``, ``EMLE_MODEL_MULTS`` and
``EMLE_MODEL_STATES`` environment variables. The declaration replaces the values
that the backend supports, e.g. ``--model-states 0 1`` for an ``omnip2x`` model
fine-tuned for two states. It applies to every backend in use, and isn't checked
against what the backend can compute, e.g. a spin multiplicity other than 1 for
``sqm`` or a closed-shell ``aimnet2`` model.

When using ``sander`` or ``sqm`` as the backend you will also need to specify
the path to an AMBER parm7 topology file for the QM region. The can be specified
using the ``--parm7`` command-line argument, or via the ``EMLE_PARM7`` environment
variable.

We also provide a flexible way of supporting external backends via a callback
function that can be specified via:

.. code-block:: bash

    emle-server --external-backend module.function

The ``function`` should take a single arugment,
an `ase.Atoms <https://wiki.fysik.dtu.dk/ase/ase/atoms.html>`__
object for the QM region, and return the energy in Hartree as a float
along with the gradients in Hartree/Bohr as a ``numpy.ndarray``.
The external backend can also be supplied using the ``EMLE_EXTERNAL_BACKEND``
environment variable. When set, the backend will take precedence over any
other backend. If the callback is a function within a local module, then
make sure that the directory containing the module is in ``sys.path``, or
is visible to ehe ``emle-server``, e.g. the server is launched from the
same directory as the module. Alternatively, use the ``--plugin-path``
to specify the path to a directory containing the module. This can also be
specified using the ``EMLE_PLUGIN_PATH`` environment variable. Make sure
that this is an absolute path so that it is visible to the server regardless
of where it is launched.

Delta-learning corrections
--------------------------

We also support the use ot delta-learning corrections to the in vacuo energies
and gradients. This can be enabled by passing *two* backends when launching the
server, e.g.:

.. code-block:: bash

    emle-server --backend torchani,deepmd

Here, the first backend is used to calculate the in vacuo energies and gradients,
and the second is used to calculate and apply the corrections.

Torch device
------------

We currently support ``CPU`` and ``CUDA`` as the device for `PyTorch <https://pytorch.org/>`__.
This can be configured using the ``EMLE_DEVICE`` environment variable, or the
``--device`` command-line argument when launching the server, e.g.:

.. code-block:: bash

    emle-server --device cuda

When no device is specified, the server will preferentially try to use ``CUDA``
if available. By default, the *first* ``CUDA`` device index will be used. If you
want to use a different device, e.g. when running on a multi-GPU system, then
you can use the following syntax:

.. code-block:: bash

    emle-server --device cuda:1

This would tell ``PyTorch`` that we want to use device index ``1``. The same
formatting works for the environemtn variable, e.g.: ``EMLE_DEVICE=cuda:1``.

Embedding method
----------------

We support *elecstrostatic", "mechanical", non-polarisable*, and *MM* embedding.
Here non-polarisable embedding using the EMLE model to predict charges for the
QM region, but ignores the induced component of the potential. MM embedding
allows the user to specify fixed MM charges for the QM atoms, with induction once
again disabled. Obviously we are advocating our electrostatic embedding scheme,
but the use of different embedding schemes provides a useful reference for
determining the benefit of using electrostatic embedding for a given system.
The embedding method can be specified using the ``EMLE_METHOD`` environment
variable, or when launching the server, e.g.:

.. code-block:: bash

    emle-server --method mechanical

The default option is (unsurprisingly) ``electrostatic``. When using ``MM``
embedding, you will also need to specify MM charges for the atoms within
the QM region. This can be done using the ``--mm-charges`` option, or via
the ``EMLE_MM_CHARGES`` environment variable. The charges should be specified
as a list of floats (space separated from the command-line, or comma separated
in the environment variable) or a path to a file. When using a file, this
should be formatted as a single column, with one line per QM atom. The units
are electron charge.

Alpha mode
----------

We support two methods for the calculation of atomic polarisabilities. The default,
``fixed``, uses a single volume scaling factor for each species. Alternatively,
``flexible``, calculates the scaling factors using Gaussian Process Regression
(GPR) using the values learned for each reference environment. The alpha mode can
be specified using the ``--alpha-mode`` command-line argument, or via the
``EMLE_ALPHA_MODE`` environment variable.

Logging
-------

Energies can be written to a file using the ``--energy-file`` command-line argument
or the ``EMLE_ENERGY_FILE`` environment variable. The frequency of logging can be
specified using ``--energy-frequency`` or ``EMLE_ENERGY_FREQUENCY``. This should be
an integer specifying the frequency, in integration steps, at which energies are
written. (The default is 0, which means that energies aren't logged.) The output
will look something like the following, where the columns specify the current step,
the in vacuo energy and the total energy.

.. code-block:: text

    #     Step            E_vac (Eh)            E_tot (Eh)
             0     -495.724193647246     -495.720214843750
             1     -495.724193662147     -495.720214843750
             2     -495.722049429755     -495.718475341797
             3     -495.717705026011     -495.714660644531
             4     -495.714381769041     -495.711761474609
             5     -495.712389051656     -495.710021972656
             6     -495.710483833889     -495.707977294922
             7     -495.708991110067     -495.706909179688
             8     -495.708890005688     -495.707183837891
             9     -495.711066677908     -495.709045410156
            10     -495.714580371718     -495.712799072266


The xyz coordinates of the QM (ML) and MM regions can be logged by providing the
``--qm-xyz-frequency`` command-line argument or by setting the
``EMLE_QM_XYZ_FREQUENCY`` environment variable (default is 0, indicating no
logging). This generates a ``qm.xyz`` file (can be changed by ``--qm-xyz-file``
argument or the ``EMLE_QM_XYZ_FILE`` environment variable) as an XYZ trajectory for
the QM region, and a ``pc.xyz`` file (controlled by ``--pc-xyz-file`` argument or
the ``EMLE_PC_XYZ_FILE`` environment variable) with the following format:

.. code-block:: text

    <number of point charges in frame1>
    charge_1 x y z
    charge_2 x y z
    ...
    charge_n x y z
    <number of point charges in frame2>
    charge_1 x y z
    charge_2 x y z
    ...

The ``qm.xyz`` and ``pc.xyz`` files can be used for :ref:`error analysis <ref_analysis>`.

End-state correction
--------------------

It is possible to use ``emle-engine`` to perform end-state correction (ESC)
for alchemical free-energy calculations. Here a λ value is used to interpolate
between the full MM (λ = 0) and EMLE (λ = 1) modified potential. To use this
feature specify the λ value from the command-line, e.g.:

.. code-block:: bash

    emle-server --lambda-interpolate 0.5

or via the ``EMLE_LAMBDA_INTERPOLATE`` environment variable. When performing
interpolation it is also necessary to specifiy the path to a topology file
for the QM region. This can be specified using the ``--parm7`` command-line
argument, or via the ``EMLE_PARM7`` environment variables You will also need
to specify the (zero-based) indices of the atoms within the QM region. To do
so, use the ``--qm-indices`` command-line argument, or the ``EMLE_QM_INDICES``
environment variable. Finally, you will need specify MM charges for the QM
atoms using the ``--mm-charges`` command-line argument or the ``EMLE_MM_CHARGES``
environment variable. These are used to calculate the electrostatic
interactions between point charges on the QM and MM regions.

It is possible to pass one or two values for λ. If a single value is used,
then the calculator will always use that value for interpolation, unless it
is updated externally using the ``--set-lambda-interpolate`` command line
option, e.g.:

.. code-block:: bash

    emle-server --set-lambda-interpolate 1

Alternatively, if two values are passed then these will be used as initial
and final values of λ, with the additional ``--interpolate-steps`` option
specifying the number of steps (calls to the server) over which λ will be
linearly interpolated. (This can also be specified using the
``EMLE_INTERPOLATE_STEPS`` environment variable.) In this case the energy
file (if written) will contain output similar to that shown below. The columns
specify the current step, the current λ value, the energy at the current
λ value, and the pure MM and EMLE energies.

.. code-block:: text

    #     Step                     λ             E(λ) (Eh)           E(λ=0) (Eh)           E(λ=1) (Eh)
             0        0.000000000000       -0.031915396452       -0.031915396452     -495.735900878906
             5        0.100000000000      -49.588279724121       -0.017992891371     -495.720855712891
            10        0.200000000000      -99.163040161133       -0.023267691955     -495.722106933594
            15        0.300000000000     -148.726318359375       -0.015972195193     -495.717071533203
            20        0.400000000000     -198.299896240234       -0.020024012774     -495.719726562500
            25        0.500000000000     -247.870407104492       -0.019878614694     -495.720947265625
            30        0.600000000000     -297.434417724609       -0.013046705164     -495.715332031250
            35        0.700000000000     -347.003417968750       -0.008571878076     -495.715515136719
            40        0.800000000000     -396.570098876953       -0.006970465649     -495.710876464844
            45        0.900000000000     -446.150207519531       -0.019694851711     -495.720275878906
            50        1.000000000000     -495.725952148438       -0.020683377981     -495.725952148438

OpenMM
======

We provide an interface between ``emle-engine`` and `OpenMM <https://openmm.org>`__
via the `Sire <https://sire.openbiosim.org>`__ molecular simulation framework.
This allows QM/MM simulations to be run with ``OpenMM`` using ``EMLE`` for the
embedding model. This provides greatly improved performance and flexibility in
comparison to the ``sander`` interface.

To use, first create and activate the pixi ``sire`` environment, which adds
``sire`` and ``openmm`` on top of the base ``emle-engine`` dependencies:

.. code-block:: bash

    pixi shell -e sire

For full instructions on how to use the ``emle-sire`` interface, see the tutorial
documentation `here <https://sire.openbiosim.org/tutorial/part08/02_emle.html>`__.

Sire's embedding is subtractive (see :ref:`ref-models-guide`), so the net
charge of the QM region must cancel between the embedding energy and the
Coulomb energy that Sire subtracts. The ``qm_charge`` of the ``EMLECalculator``
or model must therefore equal the total MM charge of the QM atoms, rounded to
the nearest integer. Sire gives a warning if they differ. With
``gpu_resident=True``, Sire passes this charge to the model itself.

When performing end-state correction simulations using the ``emle-sire`` interface
there is no need to specify the ``lambda_interpolate`` keyword when creating an
``EMLECalculator`` instance. Instead, interpolation can be enabled when creating a
``Sire`` dynamics object via the same keyword. (See the
`tutorial <https://sire.openbiosim.org/tutorial/part08/02_emle.html>`__ for details.)

.. _ref_lj_embedding:

Lennard-Jones embedding
-----------------------

By default, the Lennard-Jones interaction between the QM and MM atoms is left
to the MD engine, which uses fixed MM parameters for the QM atoms.
Alternatively, ``emle-engine`` can compute this interaction itself, using
Lennard-Jones parameters for the QM atoms that are derived from properties
predicted by the EMLE model, and so depend on the geometry of the QM region.
This is enabled with the ``dispersion_mode="lj"`` option of the
``EMLECalculator``:

.. code-block:: python

    import sire as sr

    from emle.calculator import EMLECalculator

    # Save the original LJ parameters before editing the Sire system.
    lj = [atom.property("LJ") for atom in mols.atoms()]
    lj_sigma = [p.sigma().to(sr.units.angstrom) for p in lj]
    lj_epsilon = [p.epsilon().to(sr.u("kJ mol-1")) for p in lj]

    # Disable native LJ for the QM molecules before creating the MD context.
    for mol in mols.atoms(qm_indices).molecules():
        cursor = mol.cursor()
        for atom in cursor.atoms():
            p = atom["LJ"]
            atom["LJ"] = sr.mm.LJParameter(p.sigma(), 0 * sr.units.kcal_per_mol)
        mols.update(cursor.commit())

    calculator = EMLECalculator(
        model="model.mat",
        backend="xtb",
        dispersion_mode="lj",
        qm_indices=qm_indices,
        lj_sigma=lj_sigma,
        lj_epsilon=lj_epsilon,
        lj_cutoff=12.0,
        lj_switch_distance=11.0,
    )

    qm_mols, engine = sr.qm.emle(mols, mols.atoms(qm_indices), calculator, cutoff="12A")

The options are:

* ``qm_indices``: the zero-based indices of the atoms of the QM region within
  the system, in the order in which the QM atoms are passed to the calculator.
* ``lj_sigma`` and ``lj_epsilon``: the Lennard-Jones parameters of *all* atoms
  of the system, including the QM region, in Angstrom and kJ/mol. There is one
  value per atom, in the order of the topology, i.e. the order of the atom
  indices used by the MD engine. An atom with a zero epsilon has no
  Lennard-Jones interaction, and neither do MM charges without an atom index,
  e.g. the virtual sites of four-site water models, which have no
  Lennard-Jones parameters in a force field either.
* ``lj_cutoff``: the cutoff distance in Angstrom. This is required and should
  match the cutoff of the MD engine. It must not be larger than the cutoff used
  to select the MM atoms that are passed to the calculator, since pairs that are
  not passed are not computed. This is the ``cutoff`` argument of
  ``sire.qm.emle``, which defaults to 7.5 Angstrom, so it has to be set as in
  the example above. It is also the cutoff of the electrostatic embedding. The
  calculator can't check that the two cutoffs are consistent. The pair
  distances are computed from the coordinates that the MD engine passes, as
  for the electrostatic embedding.
* ``lj_switch_distance``: the distance in Angstrom at which the interaction
  starts to be switched off, reaching zero at ``lj_cutoff``. The switching
  function is the one used by ``OpenMM``. If not set, the interaction is
  truncated at ``lj_cutoff``.

The EMLE model must contain dispersion parameters (the ``c6_Z`` and ``c6_ref``
keys of the model file), see :ref:`training <ref_dispersion_model>`, unless
``MM`` embedding is used. The
Lennard-Jones energy is added to the embedding energy, so it is part of the
energy and forces that are returned to the MD engine. The MD engine must not
compute the Lennard-Jones interaction between the QM and MM atoms as well, e.g.
set the epsilon of the QM atoms to zero there. The values passed as
``lj_epsilon`` must still be the original ones.

For each atom :math:`i` of the QM region, the model predicts an isotropic
polarisability :math:`\alpha_i`, an XDM exchange-hole dipole moment
:math:`\langle M_1^2 \rangle_i` and, optionally, a scaling factor :math:`k_i`
for its van der Waals radius, which is one if the model has no
``sigma_scale_ref`` key. In atomic units, the dispersion coefficient and the
Lennard-Jones parameters of the atom are:

.. math::

    C_{6,i} &= \tfrac{1}{2} \langle M_1^2 \rangle_i \, \alpha_i \\
    r_{\mathrm{min},i} &= 2 \times 2.54 \, \alpha_i^{1/7} \, k_i \\
    \sigma_i &= r_{\mathrm{min},i} \, / \, 2^{1/6} \\
    \epsilon_i &= C_{6,i} \, / \, (2 \, r_{\mathrm{min},i}^6)

Here :math:`2.54 \, \alpha_i^{1/7}` is the van der Waals radius of
`Fedorov et al. <https://doi.org/10.1103/PhysRevLett.121.183401>`__ and the
well depth is such that :math:`4 \epsilon_i \sigma_i^6 = C_{6,i}`. The
parameters of a pair of a QM and an MM atom follow from the Lorentz-Berthelot
combining rules, :math:`\sigma_{ij} = (\sigma_i + \sigma_j) / 2` and
:math:`\epsilon_{ij} = \sqrt{\epsilon_i \epsilon_j}`. When using ``MM``
embedding, the parameters of the QM atoms are instead those given in
``lj_sigma`` and ``lj_epsilon``.

If the model file has a ``polar_h_fold`` key, part of the dispersion
coefficient of each hydrogen bonded to nitrogen or oxygen (or to the elements
listed in the ``polar_h_partners`` key) is moved to the atom that it is bonded
to. Such a hydrogen keeps the fraction :math:`f` given by ``polar_h_fold``,
either a single value or one value per element:

.. math::

    \sqrt{C_{6,\mathrm{X}}} &\leftarrow \sqrt{C_{6,\mathrm{X}}} + (1 - \sqrt{f}) \sqrt{C_{6,\mathrm{H}}} \\
    \sqrt{C_{6,\mathrm{H}}} &\leftarrow \sqrt{f} \sqrt{C_{6,\mathrm{H}}}

When polar-H redistribution is enabled, the bonds of the QM region are
required. They are set with ``set_polar_h_bonds``, e.g. from the Sire
topology when the QM region is a single molecule, ``mol``:

.. code-block:: python

    calculator.set_polar_h_bonds(
        [(b.atom0().index().value(), b.atom1().index().value()) for b in mol.bonds()]
    )

Each bond is a pair of zero-based indices within the QM region, in the order
in which the QM atoms are passed to the calculator, i.e. positions in
``qm_indices``. An explicit empty list means there are no bonds.

A long-range correction is added for the interactions that are removed by the
cutoff and the switching function. It assumes a uniform density of the MM
atoms beyond the switching distance and uses the parameters of all MM atoms of
the system, i.e. the entries of ``lj_sigma`` and ``lj_epsilon`` that aren't in
``qm_indices``. The correction depends on the positions of the QM atoms
through their parameters, which is included in the forces. It is inversely
proportional to the volume of the cell, but its contribution to the virial is
not computed. The correction is added whenever a cell is passed to the
calculator, including when the local MM selection is empty.
``Sire`` always passes a cell, also for a system that isn't periodic,
for which it is a box around the system. The correction is only meaningful for
a periodic system, so for any other system it must be disabled with the
``lj_long_range_correction=False`` option of the ``EMLECalculator``.

There are some limitations:

* Lennard-Jones embedding needs the indices of the MM atoms, to look up their
  parameters. It is only available via the ``emle-sire`` interface, when an
  ``EMLECalculator`` is passed to ``sire.qm.emle``: ``Sire`` doesn't pass the
  indices to an ``EMLE`` model that is passed instead, and ``sander`` doesn't
  provide them, so there are no ``emle-server`` options for it. The
  ``dispersion_mode``, ``lj_sigma``, ``lj_epsilon``, ``lj_cutoff``,
  ``lj_switch_distance`` and ``lj_long_range_correction`` options aren't
  written to the settings file.
* It can't be used with the ``emle-mace`` backend, i.e. the
  ``MACEEMLEJoint`` model. The ``torchani`` and ``mace`` backends, and the
  ``ANI2xEMLE``, ``MACEEMLE`` and ``DeePMDEMLE`` models, support it: with the
  ``emle_kwargs`` constructor argument, e.g.
  ``emle_kwargs={"dispersion_mode": "lj", "lj_cutoff": 12.0}``, their
  ``forward`` methods take ``sigma_mm`` and ``epsilon_mm`` and return the
  Lennard-Jones energy as a fourth component.
* The QM region must consist of whole molecules. If it is covalently bonded
  to MM atoms then ``Sire`` adds link atoms, which have no entry in
  ``qm_indices``, and the Lennard-Jones interactions between the atoms close
  to the boundary would have to be excluded, as they are in a force field.
  This isn't supported, so the calculator raises an error if the number of QM
  atoms that it is passed differs from the number of ``qm_indices``.

When performing end-state correction simulations, the Lennard-Jones energy is
interpolated together with the other terms. The MM end state uses the
parameters of the QM atoms from ``lj_sigma`` and ``lj_epsilon``, and the EMLE
end state those predicted by the model.

The dipoles of the QM atoms are induced by the field of the MM charges, which
by default is damped with the Slater factor of the valence densities. Models
that were parametrised with the field of the bare point charges must be used
with the ``damp_induced_field=False`` option of the ``EMLECalculator``,
otherwise their induced energies differ from those they were fitted to. Like
the Lennard-Jones options, this has no ``emle-server`` option, isn't written
to the settings file and can't be used with the ``emle-mace`` backend.
