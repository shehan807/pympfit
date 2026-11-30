"""Dipole-constrained MBIS (cMBIS) charge generation via in-process Psi4.

Unlike :class:`~pympfit.mbis.psi4.Psi4MBISGenerator`, which shells out to Psi4
and lets ``oeprop`` partition the density internally, cMBIS must run its own
iterative-stockholder loop so a dipole constraint can be imposed. It therefore
imports Psi4 in process, evaluates the SCF density on a Psi4 integration grid,
and partitions it in :mod:`pympfit.cmbis._grid_isa`.
"""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from openff.units import Quantity, unit

from pympfit.cmbis._cmbis import CMBISSettings
from pympfit.cmbis._grid_isa import GridMBIS

if TYPE_CHECKING:
    from openff.recharge.charges.library import LibraryChargeParameter
    from openff.toolkit import Molecule


def _grid_density(
    molecule: "Molecule",
    conformer: Quantity,
    settings: CMBISSettings,
    *,
    minimize: bool,
    n_threads: int,
    memory: Quantity,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    Quantity,
    object,
]:
    """Run Psi4 and return the total density sampled on its integration grid.

    The geometry is kept in its input frame (``no_reorient``/``no_com``) so the
    grid points and nuclei share one coordinate system, which the dipole
    constraint relies on.

    Returns
    -------
        ``(atomic_numbers, nuclei_bohr, points_bohr, weights, density,
        final_conformer_angstrom, wavefunction)``. The wavefunction is returned
        so callers can cross-check against Psi4's own MBIS on the same grid.
    """
    import psi4  # heavy optional dependency, imported lazily
    from openff.units.elements import SYMBOLS

    xyz = conformer.m_as(unit.angstrom)
    symbols = [SYMBOLS[atom.atomic_number] for atom in molecule.atoms]
    geometry = "\n".join(
        f"{s} {x:.10f} {y:.10f} {z:.10f}"
        for s, (x, y, z) in zip(symbols, xyz, strict=True)
    )

    psi4.core.clean()
    psi4.core.clean_options()
    psi4.core.be_quiet()
    psi4.set_num_threads(n_threads)
    psi4.set_memory(int(memory.m_as(unit.byte)))

    pmol = psi4.geometry(
        f"0 1\n{geometry}\nunits angstrom\nno_reorient\nno_com\nsymmetry c1"
    )
    psi4.set_options(
        {
            "basis": settings.basis,
            "scf_type": "df",
            "e_convergence": settings.e_convergence,
            "d_convergence": settings.d_convergence,
            "dft_radial_points": settings.dft_radial_points,
            "dft_spherical_points": settings.dft_spherical_points,
            # Mirror the grid onto Psi4's own MBIS so callers can compare.
            "mbis_radial_points": settings.dft_radial_points,
            "mbis_spherical_points": settings.dft_spherical_points,
            "mbis_d_convergence": settings.mbis_d_convergence,
            "max_radial_moment": settings.max_radial_moment,
        }
    )
    if minimize:
        psi4.optimize(settings.method)
    _, wfn = psi4.energy(settings.method, return_wfn=True)

    # Build an LDA collocation engine purely to get a grid + density evaluator.
    superfunctional = psi4.driver.dft.build_superfunctional("SVWN", restricted=True)[0]
    vbase = psi4.core.VBase.build(wfn.basisset(), superfunctional, "RV")
    vbase.initialize()
    points_fn = vbase.properties()[0]
    points_fn.set_pointers(wfn.Da())

    coords: list[NDArray[np.float64]] = []
    weights: list[NDArray[np.float64]] = []
    density: list[NDArray[np.float64]] = []
    for block_index in range(vbase.nblocks()):
        block = vbase.get_block(block_index)
        n = block.npoints()
        points_fn.compute_points(block)
        # "RV" (restricted) => RHO_A is the total (alpha + beta) density.
        density.append(np.array(points_fn.point_values()["RHO_A"])[:n])
        weights.append(np.array(block.w()))
        coords.append(np.c_[block.x(), block.y(), block.z()])

    atomic_numbers = np.array([pmol.Z(i) for i in range(pmol.natom())])
    nuclei = np.array(pmol.geometry())  # Bohr
    final_conformer = (nuclei * unit.bohr).to(unit.angstrom)
    return (
        atomic_numbers,
        nuclei,
        np.vstack(coords),
        np.concatenate(weights),
        np.concatenate(density),
        final_conformer,
        wfn,
    )


class Psi4CMBISGenerator:
    """Generate dipole-constrained MBIS (cMBIS) atomic charges using Psi4."""

    @classmethod
    def generate(
        cls,
        molecule: "Molecule",
        conformer: Quantity,
        settings: CMBISSettings,
        *,
        minimize: bool = False,
        n_threads: int = 1,
        memory: Quantity = 500 * unit.mebibytes,
    ) -> tuple[Quantity, NDArray[np.float64]]:
        """Generate cMBIS charges for a single conformer.

        Parameters
        ----------
        molecule
            The molecule to generate charges for.
        conformer
            The conformer to analyse.
        settings
            The cMBIS settings (QM level, grid, convergence controls).
        minimize
            Whether to optimize the geometry at ``settings.method`` first.
        n_threads
            Number of threads for the Psi4 calculation.
        memory
            Memory to make available to Psi4.

        Returns
        -------
            The final conformer [A] (identical to ``conformer`` when
            ``minimize`` is ``False``) and the cMBIS charges, one per atom.
        """
        atomic_numbers, nuclei, points, weights, density, final_conformer, _ = (
            _grid_density(
                molecule,
                conformer,
                settings,
                minimize=minimize,
                n_threads=n_threads,
                memory=memory,
            )
        )
        grid = GridMBIS(atomic_numbers, nuclei, points, weights, density)
        kappa = grid.solve_dipole_constrained(
            settings.isa_convergence,
            settings.isa_max_iter,
            settings.constraint_convergence,
            settings.constraint_max_iter,
        )
        return final_conformer, grid.charges(kappa)


def generate_cmbis_charge_parameter(
    molecule: "Molecule",
    conformer: Quantity,
    settings: CMBISSettings,
    *,
    minimize: bool = False,
    n_threads: int = 1,
    memory: Quantity = 500 * unit.mebibytes,
) -> "LibraryChargeParameter":
    """Generate cMBIS charges and wrap them in a ``LibraryChargeParameter``."""
    from openff.toolkit import Molecule

    from pympfit.mpfit._mpfit import molecule_to_mpfit_library_charge

    _, charges = Psi4CMBISGenerator.generate(
        molecule,
        conformer,
        settings,
        minimize=minimize,
        n_threads=n_threads,
        memory=memory,
    )
    parameter = molecule_to_mpfit_library_charge(
        Molecule.from_mapped_smiles(
            molecule.to_smiles(mapped=True), allow_undefined_stereo=True
        )
    )
    parameter.value = charges.tolist()
    return parameter
