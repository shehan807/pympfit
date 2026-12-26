"""Grid-based MBIS and dipole-constrained MBIS (cMBIS) partitioning.

Implements the Minimal Basis Iterative Stockholder decomposition
(Verstraelen et al., JCTC 2016, 12, 3894) and its dipole-constrained variant
(Mikkelsen & Jensen, JCTC 2025, 21, 1179) on a precomputed grid of the total
electron density. Psi4's built-in MBIS cannot be constrained, so the stockholder
iterations are run here in numpy where a Lagrange multiplier can be injected.

The constraint forces the atomic charges to reproduce the molecular dipole: the
weight denominator carries a factor ``exp(kappa . R_A)`` whose 3-vector ``kappa``
is solved by Newton-Raphson so that ``sum_A q_A R_A == mu_ref``. ``kappa = 0``
recovers plain MBIS. All quantities are in atomic units (Bohr).
"""

import numpy as np
from numpy.typing import NDArray

# Electrons filling each successive principal shell (2 n^2): the aufbau caps used to
# split the pro-atom populations when there are more than two shells.
_SHELL_CAPS = (2, 8, 18, 32, 50)


def _shell_count(atomic_number: float) -> int:
    """Return the number of MBIS shells for an element: one per occupied period.

    H/He use 1 shell and period-2 atoms (Li-Ne) 2; third-row atoms (Na-Ar,
    including P/S/Cl) use 3, fourth-row atoms (K-Kr, including Br) 4, and so on,
    so a third-row valence shell is not merged with its neon-like core.
    """
    z = float(atomic_number)
    for n, z_max in enumerate((2, 10, 18, 36, 54, 86), start=1):
        if z <= z_max:
            return n
    return 7


def _init_shells(atomic_number: float) -> tuple[list[float], list[float]]:
    """Return the initial pro-atom shell populations and widths for one atom.

    Core shells take their aufbau fill (2 n^2 electrons) and the outermost shell
    the remainder; widths are spaced geometrically from a tight core (0.5/Z) to a
    diffuse valence (1/sqrt(Z)). One shell gives [Z], [0.5] and two shells give
    [2, Z-2], [0.5/Z, 1/sqrt(Z)] (Verstraelen et al.).
    """
    z = float(atomic_number)
    m = _shell_count(z)
    if m == 1:
        return [z], [0.5]
    populations: list[float] = []
    remaining = z
    for i in range(m):
        cap = _SHELL_CAPS[i] if i < len(_SHELL_CAPS) else remaining
        pop = remaining if i == m - 1 else float(min(cap, remaining))
        populations.append(pop)
        remaining -= pop
    s_core, s_valence = 0.5 / z, 1.0 / np.sqrt(z)
    widths = [s_core * (s_valence / s_core) ** (i / (m - 1)) for i in range(m)]
    return populations, widths


class GridMBIS:
    """MBIS / cMBIS stockholder partitioning of a density sampled on a grid."""

    def __init__(
        self,
        atomic_numbers: NDArray[np.float64],
        coordinates: NDArray[np.float64],
        points: NDArray[np.float64],
        weights: NDArray[np.float64],
        density: NDArray[np.float64],
    ) -> None:
        """Store the grid data and initialise the pro-atom shell parameters.

        Parameters
        ----------
        atomic_numbers
            Nuclear charges, shape (n_atoms,).
        coordinates
            Nuclear coordinates in Bohr, shape (n_atoms, 3).
        points
            Grid point coordinates in Bohr, shape (n_points, 3).
        weights
            Quadrature weights, shape (n_points,).
        density
            Total electron density at each grid point, shape (n_points,).
        """
        self.Z = np.asarray(atomic_numbers, dtype=float)
        self.R = np.asarray(coordinates, dtype=float)
        self.points = np.asarray(points, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.density = np.asarray(density, dtype=float)

        # Map each shell to its atom, and precompute nucleus-grid distances.
        self._atom = np.concatenate(
            [[a] * _shell_count(z) for a, z in enumerate(self.Z)]
        )
        self._d = np.linalg.norm(self.points[None, :, :] - self.R[:, None, :], axis=-1)

        # Initial shell populations N and widths s, one group per atom.
        populations: list[float] = []
        widths: list[float] = []
        for z in self.Z:
            atom_pop, atom_widths = _init_shells(z)
            populations += atom_pop
            widths += atom_widths
        self._N = np.array(populations)
        self._s = np.array(widths)

    def _shell_density(self) -> NDArray[np.float64]:
        """Slater pro-atom shell densities N/(8 pi s^3) exp(-r/s)."""
        d = self._d[self._atom]
        return (
            self._N[:, None]
            / (8.0 * np.pi * self._s[:, None] ** 3)
            * np.exp(-d / self._s[:, None])
        )

    def _shell_weights(self, kappa: NDArray[np.float64]) -> NDArray[np.float64]:
        """Stockholder shell weights with the cMBIS factor exp(kappa . R_A)."""
        c = np.exp(self.R @ kappa)[self._atom]
        numerator = self._shell_density() * c[:, None]
        return numerator / np.maximum(numerator.sum(0), 1e-300)

    def _atom_weights(self, kappa: NDArray[np.float64]) -> NDArray[np.float64]:
        """Atom weights, summing the shell weights that belong to each atom."""
        shell_weights = self._shell_weights(kappa)
        return np.array(
            [shell_weights[self._atom == a].sum(0) for a in range(len(self.Z))]
        )

    def _update(self, kappa: NDArray[np.float64]) -> None:
        """Refresh the shell populations N and widths s (Verstraelen eqs 17-18)."""
        shell_weights = self._shell_weights(kappa)
        weighted_density = self.weights * self.density
        self._N = shell_weights @ weighted_density
        self._s = (
            (shell_weights * self._d[self._atom]) @ weighted_density / (3.0 * self._N)
        )

    def charges(self, kappa: NDArray[np.float64] | None = None) -> NDArray[np.float64]:
        """Return atomic charges Z_A - integral of the atom's weighted density."""
        if kappa is None:
            kappa = np.zeros(3)
        weighted_density = self.weights * self.density
        return self.Z - self._atom_weights(kappa) @ weighted_density

    def reference_dipole(self) -> NDArray[np.float64]:
        """Molecular dipole of the grid density (nuclei minus electrons), in au."""
        return self.Z @ self.R - (self.weights * self.density) @ self.points

    def converge(self, tol: float, max_iter: int) -> None:
        """Iterate the unbonded (kappa = 0) MBIS updates to self-consistency."""
        kappa = np.zeros(3)
        for _ in range(max_iter):
            previous = self.charges(kappa)
            self._update(kappa)
            if np.abs(self.charges(kappa) - previous).max() < tol:
                return
        msg = "MBIS self-consistency did not converge"
        raise RuntimeError(msg)

    def _solve_kappa(
        self,
        kappa: NDArray[np.float64],
        reference_dipole: NDArray[np.float64],
        tol: float,
        max_iter: int,
    ) -> NDArray[np.float64]:
        """Newton-Raphson for kappa so sum_A q_A R_A == reference_dipole.

        Shell parameters are held fixed; the analytic Jacobian uses the
        per-point weighted-mean position (Mikkelsen & Jensen eqs 26-27). For
        planar molecules kappa has no effect out of the plane, so the step
        and the convergence test are restricted to the directions kappa can
        reach; any out-of-plane residual is grid noise and is left alone.
        """
        weighted_density = self.weights * self.density
        for _ in range(max_iter):
            atom_weights = self._atom_weights(kappa)
            residual = (
                self.Z - atom_weights @ weighted_density
            ) @ self.R - reference_dipole
            mean_position = atom_weights.T @ self.R
            # dq_A/dkappa_j = -integral rho w_A (R_Aj - mean_j)
            dq = -np.einsum(
                "ap,p,apj->aj",
                atom_weights,
                weighted_density,
                self.R[:, None, :] - mean_position[None, :, :],
            )
            u, s, vt = np.linalg.svd(self.R.T @ dq)
            live = s > 1e-8 * s[0]
            reachable = u[:, live].T @ residual
            if np.abs(reachable).max() < tol:
                return kappa
            kappa = kappa - vt[live].T @ (reachable / s[live])
        msg = "Dipole-constraint Newton iteration did not converge"
        raise RuntimeError(msg)

    def solve_dipole_constrained(
        self,
        isa_tol: float,
        isa_max_iter: int,
        newton_tol: float,
        newton_max_iter: int,
    ) -> NDArray[np.float64]:
        """Run the two-stage cMBIS loop and return the converged kappa.

        Alternates the Newton solve for kappa (shells fixed) with the MBIS
        population/width updates (kappa fixed) until the charges converge.
        """
        reference_dipole = self.reference_dipole()
        kappa = np.zeros(3)
        for _ in range(isa_max_iter):
            previous = self.charges(kappa)
            kappa = self._solve_kappa(
                kappa, reference_dipole, newton_tol, newton_max_iter
            )
            self._update(kappa)
            if np.abs(self.charges(kappa) - previous).max() < isa_tol:
                return self._solve_kappa(
                    kappa, reference_dipole, newton_tol, newton_max_iter
                )
        msg = "cMBIS self-consistency did not converge"
        raise RuntimeError(msg)
