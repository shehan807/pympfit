"""Tests for dipole-constrained MBIS (cMBIS).

The paper (Mikkelsen & Jensen, JCTC 2025, 21, 1179) publishes no geometries, so
its conformer-specific Table 1 numbers are not bit-reproducible. What *is*
reproducible is the analytic guarantee the method rests on: the constrained
charges reproduce the molecular dipole exactly (Table 1's "%-mu = 100" column).
These tests check that guarantee, plus that the unconstrained path matches
Psi4's own MBIS, plus (slow) the qualitative Table 1 dipole-overshoot trend.
"""

import numpy as np
import pytest
from openff.units import unit

from pympfit.cmbis._cmbis import CMBISSettings
from pympfit.cmbis._grid_isa import GridMBIS


def test_dipole_constraint_solver_reproduces_dipole():
    """Newton solver drives the charge dipole onto the reference dipole.

    Pure-numpy check on a synthetic density (no QM): four non-coplanar,
    hydrogen-like centres carrying an asymmetric sum of Slater densities whose
    width matches the pro-atom shells, verifying the solver drives
    ``sum_a q_a R_a`` onto the reference dipole.
    """
    width = 0.5
    populations = np.array([1.2, 0.9, 0.7, 0.5])
    atomic_numbers = np.ones(4)
    coordinates = np.array(
        [[1.4, 0.0, 0.0], [-0.7, 1.2, 0.3], [-0.7, -1.2, 0.3], [0.0, 0.1, 1.6]]
    )
    axis = np.linspace(-4.0, 4.0, 40)
    points = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    weights = np.full(len(points), (axis[1] - axis[0]) ** 3)
    distances = np.linalg.norm(points[None] - coordinates[:, None], axis=-1)
    slater = np.exp(-distances / width) / (8 * np.pi * width**3)
    density = (populations[:, None] * slater).sum(0)

    grid = GridMBIS(atomic_numbers, coordinates, points, weights, density)
    reference = grid.reference_dipole()
    kappa = grid._solve_kappa(np.zeros(3), reference, tol=1e-10, max_iter=100)

    residual = grid.charges(kappa) @ grid.R - reference
    assert np.abs(residual).max() < 1e-7


@pytest.mark.parametrize(
    ("atomic_number", "populations"),
    [
        (1, [1.0]),
        (8, [2.0, 6.0]),
        (16, [2.0, 8.0, 6.0]),
        (35, [2.0, 8.0, 18.0, 7.0]),
    ],
)
def test_pro_atom_has_one_shell_per_period(atomic_number, populations):
    """Pro-atoms get one shell per occupied period, seeded by aufbau fill."""
    from pympfit.cmbis._grid_isa import _init_shells, _shell_count

    atom_populations, atom_widths = _init_shells(atomic_number)

    assert _shell_count(atomic_number) == len(populations)
    assert atom_populations == populations
    assert np.all(np.diff(atom_widths) > 0) or len(atom_widths) == 1


@pytest.fixture(scope="module")
def water_grid():
    """Water density on a Psi4 grid plus Psi4's own MBIS charges (computed once)."""
    psi4 = pytest.importorskip("psi4")
    from openff.recharge.utilities.molecule import extract_conformers
    from openff.toolkit import Molecule

    from pympfit.cmbis.psi4 import _grid_density

    molecule = Molecule.from_smiles("O")
    molecule.generate_conformers(n_conformers=1)
    [conformer] = extract_conformers(molecule)
    settings = CMBISSettings(method="scf", basis="sto-3g")

    atomic_numbers, nuclei, points, weights, density, _, wfn = _grid_density(
        molecule,
        conformer,
        settings,
        minimize=False,
        n_threads=1,
        memory=1 * unit.gibibytes,
    )
    psi4.oeprop(wfn, "MBIS_CHARGES", title="MBIS")
    psi4_mbis = np.asarray(wfn.variable("MBIS CHARGES")).ravel()
    return atomic_numbers, nuclei, points, weights, density, psi4_mbis, settings


def test_cmbis_kappa0_matches_psi4_mbis(water_grid):
    """With no constraint, the grid stockholder reproduces Psi4's own MBIS."""
    atomic_numbers, nuclei, points, weights, density, psi4_mbis, settings = water_grid
    grid = GridMBIS(atomic_numbers, nuclei, points, weights, density)
    grid.converge(settings.isa_convergence, settings.isa_max_iter)
    assert np.abs(grid.charges() - psi4_mbis).max() < 1e-5


def test_cmbis_reproduces_molecular_dipole(water_grid):
    """The constrained charges reproduce the molecular dipole (Table 1 %-mu=100)."""
    atomic_numbers, nuclei, points, weights, density, _, settings = water_grid
    grid = GridMBIS(atomic_numbers, nuclei, points, weights, density)
    kappa = grid.solve_dipole_constrained(
        settings.isa_convergence,
        settings.isa_max_iter,
        settings.constraint_convergence,
        settings.constraint_max_iter,
    )
    # In-plane components reach ~1e-13; the out-of-plane component is bounded
    # by the grid's neutrality floor (d * sum q, ~1e-7 for a planar molecule).
    residual = grid.charges(kappa) @ grid.R - grid.reference_dipole()
    assert np.abs(residual).max() < 1e-5


def test_cmbis_converges_for_planar_molecule():
    """Formaldehyde: kappa has no out-of-plane effect, so it must stay bounded.

    The out-of-plane dipole is grid noise that no kappa can remove; the solver
    must converge on the in-plane part instead of chasing it.
    """
    pytest.importorskip("psi4")
    from openff.recharge.utilities.molecule import extract_conformers
    from openff.toolkit import Molecule

    from pympfit.cmbis.psi4 import _grid_density

    molecule = Molecule.from_smiles("C=O")
    molecule.generate_conformers(n_conformers=1)
    [conformer] = extract_conformers(molecule)
    settings = CMBISSettings(method="scf", basis="sto-3g")

    atomic_numbers, nuclei, points, weights, density, _, _ = _grid_density(
        molecule,
        conformer,
        settings,
        minimize=False,
        n_threads=1,
        memory=1 * unit.gibibytes,
    )
    grid = GridMBIS(atomic_numbers, nuclei, points, weights, density)
    kappa = grid.solve_dipole_constrained(
        settings.isa_convergence,
        settings.isa_max_iter,
        settings.constraint_convergence,
        settings.constraint_max_iter,
    )
    residual = grid.charges(kappa) @ grid.R - grid.reference_dipole()
    assert np.abs(residual).max() < 1e-5
    assert np.linalg.norm(kappa) < 0.1


@pytest.mark.slow
def test_cmbis_reproduces_mikkelsen_dipole_trend():
    """Literature trend (Mikkelsen & Jensen Table 1), on our own geometry.

    The paper reports that MBIS charges overshoot the molecular dipole (%-mu
    ~110-117 for the fluoroalkanols) and that cMBIS_c-d drives it to exactly
    100. The paper's coordinates are only shown as images, so we optimize our
    own gauche fluoromethanol at the paper's level (wB97X-D/aug-pcseg-1) and
    check the trend, not the exact digits.
    """
    pytest.importorskip("psi4")
    from openff.recharge.utilities.molecule import extract_conformers
    from openff.toolkit import Molecule

    from pympfit.cmbis.psi4 import _grid_density

    molecule = Molecule.from_smiles("OCF")
    molecule.generate_conformers(n_conformers=1)
    [conformer] = extract_conformers(molecule)
    settings = CMBISSettings(method="wb97x-d", basis="aug-pcseg-1")

    atomic_numbers, nuclei, points, weights, density, _, _ = _grid_density(
        molecule,
        conformer,
        settings,
        minimize=True,
        n_threads=4,
        memory=4 * unit.gibibytes,
    )

    mbis = GridMBIS(atomic_numbers, nuclei, points, weights, density)
    mbis.converge(settings.isa_convergence, settings.isa_max_iter)
    q_mbis = mbis.charges()
    reference = mbis.reference_dipole()
    pct_mbis = 100 * np.linalg.norm(q_mbis @ nuclei) / np.linalg.norm(reference)

    cmbis = GridMBIS(atomic_numbers, nuclei, points, weights, density)
    kappa = cmbis.solve_dipole_constrained(
        settings.isa_convergence,
        settings.isa_max_iter,
        settings.constraint_convergence,
        settings.constraint_max_iter,
    )
    q_cmbis = cmbis.charges(kappa)
    pct_cmbis = 100 * np.linalg.norm(q_cmbis @ nuclei) / np.linalg.norm(reference)
    mad_q = np.abs(q_cmbis - q_mbis).mean()

    assert pct_mbis > 105.0  # MBIS overshoots the dipole
    assert abs(pct_cmbis - 100.0) < 0.5  # cMBIS reproduces it exactly
    assert 0.01 < mad_q < 0.05  # magnitude of the charge correction
