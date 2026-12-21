User Guide
==========

This guide covers the main components and workflows in PyMPFIT.

GDMA Settings
-------------

The ``GDMASettings`` class configures the quantum chemistry calculation for
distributed multipole analysis.

.. code-block:: python

    from pympfit import GDMASettings

    settings = GDMASettings(
        basis="aug-cc-pvdz",      # Basis set
        method="hf",              # QM method (hf, pbe0, mp2, etc.)
        limit=2,                  # Max multipole rank (2 = up to quadrupole)
        radius=["C", 0.65, "N", 0.55, "H", 0.30],  # per-element DMA radius overrides (Angstrom)
        # switch is chosen from the basis when not given: 0.0 (standard DMA) for basis
        # sets without diffuse functions, 4.0 for augmented/diffuse ones such as this one
    )

Working with Multiple Conformers
--------------------------------

MPFIT can average over multiple conformers for more robust charge fitting.

.. code-block:: python

    from openff.toolkit import Molecule
    from openff.recharge.utilities.molecule import extract_conformers
    from pympfit import (
        generate_mpfit_charge_parameter,
        GDMASettings,
        Psi4GDMAGenerator,
        MoleculeGDMARecord,
    )

    molecule = Molecule.from_smiles("CCO")
    molecule.generate_conformers(n_conformers=5)

    settings = GDMASettings(basis="aug-cc-pvdz", method="hf", limit=2)

    # Generate GDMA data for each conformer
    records = []
    for conformer in extract_conformers(molecule):
        coords, multipoles = Psi4GDMAGenerator.generate(molecule, conformer, settings)
        records.append(
            MoleculeGDMARecord.from_molecule(molecule, coords, multipoles, settings)
        )

    # Fit charges using all conformers
    library_charge = generate_mpfit_charge_parameter(records=records)

Storing GDMA Records
--------------------

Use ``MoleculeGDMAStore`` to persist GDMA data to a SQLite database.

.. code-block:: python

    from pympfit.gdma.storage import MoleculeGDMAStore

    # Create or open a store
    store = MoleculeGDMAStore("gdma_data.sqlite")

    # Store records
    for record in records:
        store.store(record)

    # Retrieve records by SMILES
    retrieved = store.retrieve(smiles="[H:1][C:2]([H:3])([H:4])[C:5]([H:6])([H:7])[O:8][H:9]")

MBIS Settings
-------------

MBIS (minimal basis iterative stockholder) is a second way to get the atomic
multipoles that MPFIT fits to. It runs natively in Psi4, so it needs nothing beyond
``psi4`` itself. The ``MBISSettings`` class configures that calculation.

.. code-block:: python

    from pympfit import MBISSettings

    settings = MBISSettings(
        basis="def2-SVP",     # Basis set
        method="pbe0",        # QM method
        max_moment=3,         # Highest moment kept (1=charges, 2=dipoles, 3=quadrupoles)
    )

Generating MBIS Data and Charges
--------------------------------

The workflow follows the same shape as GDMA. Run Psi4 to get the multipoles, wrap
them in a record, then either read the raw MBIS charges or refit them with MPFIT.

.. code-block:: python

    from openff.toolkit import Molecule
    from openff.recharge.utilities.molecule import extract_conformers
    from pympfit import (
        MBISSettings,
        Psi4MBISGenerator,
        MoleculeMBISRecord,
        extract_mbis_charges,
        generate_mpfit_charge_parameter,
        MPFITSVDSolver,
    )

    molecule = Molecule.from_smiles("CCO")
    molecule.generate_conformers(n_conformers=1)
    [conformer] = extract_conformers(molecule)

    settings = MBISSettings(basis="def2-SVP", method="pbe0")
    coords, multipoles = Psi4MBISGenerator.generate(molecule, conformer, settings)
    record = MoleculeMBISRecord.from_molecule(molecule, coords, multipoles, settings)

    # The raw MBIS charges straight from Psi4:
    mbis_charges = extract_mbis_charges(record)

    # Or refit point charges to the MBIS multipoles with the same solver:
    fitted_charges = generate_mpfit_charge_parameter([record], MPFITSVDSolver())

MBIS records persist just like GDMA records, using ``MoleculeMBISStore``:

.. code-block:: python

    from pympfit.mbis.storage import MoleculeMBISStore

    store = MoleculeMBISStore("mbis_data.sqlite")
    store.store(record)

Constrained MBIS (cMBIS)
------------------------

cMBIS constrains the MBIS atomic charges to reproduce the molecular dipole
exactly (Mikkelsen & Jensen, JCTC 2025, 21, 1179), where plain MBIS charges tend
to overpolarize it. ``Psi4CMBISGenerator`` runs its own stockholder partitioning
so the constraint can be imposed, and ``generate_cmbis_charge_parameter`` returns
the charges directly.

.. code-block:: python

    from openff.toolkit import Molecule
    from openff.recharge.utilities.molecule import extract_conformers
    from pympfit import CMBISSettings, generate_cmbis_charge_parameter

    molecule = Molecule.from_smiles("CCO")
    molecule.generate_conformers(n_conformers=1)
    [conformer] = extract_conformers(molecule)

    settings = CMBISSettings(basis="def2-SVP", method="pbe0")
    charges = generate_cmbis_charge_parameter(molecule, conformer, settings)

Solver Options
--------------

MPFIT uses SVD (Singular Value Decomposition) to solve the per-site fitting problem.

.. code-block:: python

    from pympfit import MPFITSVDSolver

    # Default solver with default threshold
    solver = MPFITSVDSolver()

    # Or customize the SVD threshold for numerical stability
    solver = MPFITSVDSolver(svd_threshold=1e-4)

    library_charge = generate_mpfit_charge_parameter(
        records=records,
        solver=solver,
    )
