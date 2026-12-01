"""Transform Cartesian multipoles to spherical harmonics representation.

This module provides functions to convert MBIS Cartesian multipoles to
spherical harmonic representation for compatibility with GDMA-style output.

MBIS produces Cartesian multipoles with the following shapes:
- q (charge): (N, 1)
- mu (dipole): (N, 3)
- theta (quadrupole): (N, 3, 3)
- omega (octupole): (N, 3, 3, 3)

The spherical harmonic representation uses (2l+1) components per rank:
- l=0 (monopole): 1 component  -> Q00
- l=1 (dipole): 3 components   -> Q10, Q11c, Q11s
- l=2 (quadrupole): 5 components -> Q20, Q21c, Q21s, Q22c, Q22s
- l=3 (octupole): 7 components -> Q30, Q31c, Q31s, Q32c, Q32s, Q33c, Q33s

References
----------
The transformations are based on the standard relationships between
Cartesian and spherical tensor components. See Stone, "The Theory of
Intermolecular Forces", 2nd ed., Oxford University Press, 2013.
"""

import numpy as np
from numpy.typing import NDArray


def cartesian_to_spherical_dipole(
    mu: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert Cartesian dipole to spherical harmonics.

    Parameters
    ----------
    mu
        Cartesian dipole array of shape (N, 3) where columns are [x, y, z].

    Returns
    -------
    NDArray[np.float64]
        Spherical harmonic dipole array of shape (N, 3).
        Order: [Q10, Q11c, Q11s] = [z, x, y]
    """
    n_atoms = mu.shape[0]
    spherical = np.zeros((n_atoms, 3))

    # μz = Q10
    # μx = Q11c
    # μy = Q11s
    spherical[:, 0] = mu[:, 2]  # Q10 = μz
    spherical[:, 1] = mu[:, 0]  # Q11c = μx
    spherical[:, 2] = mu[:, 1]  # Q11s = μy

    return spherical


def cartesian_to_spherical_quadrupole(
    theta: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert a raw Cartesian quadrupole to real spherical harmonics.

    Takes the raw (non-traceless) Cartesian second moment ``M_ab = sum q a b``
    reported by Psi4 MBIS and returns the real regular solid harmonic
    multipoles ``Q_lm = sum q R_lm(r)`` (Stone convention), matching the
    ``_regular_solid_harmonic`` basis the fit targets::

        Q20  = M_zz - (M_xx + M_yy) / 2
        Q21c = sqrt(3) M_xz
        Q21s = sqrt(3) M_yz
        Q22c = (sqrt(3) / 2) (M_xx - M_yy)
        Q22s = sqrt(3) M_xy

    Parameters
    ----------
    theta
        Cartesian quadrupole tensor of shape (N, 3, 3).

    Returns
    -------
    NDArray[np.float64]
        Spherical harmonic quadrupole array of shape (N, 5).
        Order: [Q20, Q21c, Q21s, Q22c, Q22s]
    """
    n_atoms = theta.shape[0]
    spherical = np.zeros((n_atoms, 5))

    sqrt3 = np.sqrt(3.0)

    for i in range(n_atoms):
        xx = theta[i, 0, 0]
        yy = theta[i, 1, 1]
        zz = theta[i, 2, 2]
        xy = theta[i, 0, 1]
        xz = theta[i, 0, 2]
        yz = theta[i, 1, 2]

        # Q20 = M_zz - (M_xx + M_yy) / 2
        spherical[i, 0] = zz - 0.5 * (xx + yy)

        # Q21c = sqrt(3) M_xz
        spherical[i, 1] = sqrt3 * xz

        # Q21s = sqrt(3) M_yz
        spherical[i, 2] = sqrt3 * yz

        # Q22c = (sqrt(3) / 2) (M_xx - M_yy)
        spherical[i, 3] = (sqrt3 / 2.0) * (xx - yy)

        # Q22s = sqrt(3) M_xy
        spherical[i, 4] = sqrt3 * xy

    return spherical


def cartesian_to_spherical_octupole(
    omega: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert a raw Cartesian octupole to real spherical harmonics.

    Takes the raw (non-traceless) Cartesian third moment ``M_abc = sum q a b c``
    reported by Psi4 MBIS and returns the real regular solid harmonic
    multipoles ``Q_lm = sum q R_lm(r)`` (Stone convention)::

        Q30  = M_zzz - (3/2) (M_xxz + M_yyz)
        Q31c = sqrt(6)/4 (4 M_xzz - M_xxx - M_xyy)
        Q31s = sqrt(6)/4 (4 M_yzz - M_xxy - M_yyy)
        Q32c = sqrt(15)/2 (M_xxz - M_yyz)
        Q32s = sqrt(15) M_xyz
        Q33c = sqrt(10)/4 (M_xxx - 3 M_xyy)
        Q33s = sqrt(10)/4 (3 M_xxy - M_yyy)

    Parameters
    ----------
    omega
        Cartesian octupole tensor of shape (N, 3, 3, 3).

    Returns
    -------
    NDArray[np.float64]
        Spherical harmonic octupole array of shape (N, 7).
        Order: [Q30, Q31c, Q31s, Q32c, Q32s, Q33c, Q33s]
    """
    n_atoms = omega.shape[0]
    spherical = np.zeros((n_atoms, 7))

    sqrt6 = np.sqrt(6.0)
    sqrt10 = np.sqrt(10.0)
    sqrt15 = np.sqrt(15.0)

    for i in range(n_atoms):
        # Extract Cartesian components
        xxx = omega[i, 0, 0, 0]
        xxy = omega[i, 0, 0, 1]
        xxz = omega[i, 0, 0, 2]
        xyy = omega[i, 0, 1, 1]
        xyz = omega[i, 0, 1, 2]
        xzz = omega[i, 0, 2, 2]
        yyy = omega[i, 1, 1, 1]
        yyz = omega[i, 1, 1, 2]
        yzz = omega[i, 1, 2, 2]
        zzz = omega[i, 2, 2, 2]

        # Q30 = M_zzz - (3/2)(M_xxz + M_yyz)
        spherical[i, 0] = zzz - 1.5 * (xxz + yyz)

        # Q31c = sqrt(6)/4 (4 M_xzz - M_xxx - M_xyy)
        spherical[i, 1] = (sqrt6 / 4.0) * (4.0 * xzz - xxx - xyy)

        # Q31s = sqrt(6)/4 (4 M_yzz - M_xxy - M_yyy)
        spherical[i, 2] = (sqrt6 / 4.0) * (4.0 * yzz - xxy - yyy)

        # Q32c = sqrt(15)/2 (M_xxz - M_yyz)
        spherical[i, 3] = (sqrt15 / 2.0) * (xxz - yyz)

        # Q32s = sqrt(15) M_xyz
        spherical[i, 4] = sqrt15 * xyz

        # Q33c = sqrt(10)/4 (M_xxx - 3 M_xyy)
        spherical[i, 5] = (sqrt10 / 4.0) * (xxx - 3.0 * xyy)

        # Q33s = sqrt(10)/4 (3 M_xxy - M_yyy)
        spherical[i, 6] = (sqrt10 / 4.0) * (3.0 * xxy - yyy)

    return spherical


def cartesian_to_spherical_multipoles(
    charges: NDArray[np.float64],
    dipoles: NDArray[np.float64] | None = None,
    quadrupoles: NDArray[np.float64] | None = None,
    octupoles: NDArray[np.float64] | None = None,
    max_moment: int = 4,
) -> NDArray[np.float64]:
    """Convert MBIS Cartesian multipoles to spherical harmonic representation.

    Parameters
    ----------
    charges
        MBIS charges of shape (N,) or (N, 1).
    dipoles
        MBIS dipoles of shape (N, 3), or None.
    quadrupoles
        MBIS quadrupoles of shape (N, 3, 3), or None.
    octupoles
        MBIS octupoles of shape (N, 3, 3, 3), or None.
    max_moment
        Maximum multipole moment to include (1-4).
        1=charges, 2=+dipoles, 3=+quadrupoles, 4=+octupoles.

    Returns
    -------
    NDArray[np.float64]
        Combined spherical harmonic multipole array of shape (N, n_components)
        where n_components = max_moment^2.
        Components are ordered as:
        - l=0: Q00 (index 0)
        - l=1: Q10, Q11c, Q11s (indices 1-3)
        - l=2: Q20, Q21c, Q21s, Q22c, Q22s (indices 4-8)
        - l=3: Q30, Q31c, Q31s, Q32c, Q32s, Q33c, Q33s (indices 9-15)
    """
    charges = np.atleast_1d(charges.flatten())
    n_atoms = len(charges)
    n_components = max_moment**2
    multipoles = np.zeros((n_atoms, n_components))

    # l=0: Monopole (charge)
    multipoles[:, 0] = charges

    # l=1: Dipole
    if max_moment >= 2 and dipoles is not None:
        spherical_dipoles = cartesian_to_spherical_dipole(dipoles)
        multipoles[:, 1:4] = spherical_dipoles

    # l=2: Quadrupole
    if max_moment >= 3 and quadrupoles is not None:
        spherical_quadrupoles = cartesian_to_spherical_quadrupole(quadrupoles)
        multipoles[:, 4:9] = spherical_quadrupoles

    # l=3: Octupole
    if max_moment >= 4 and octupoles is not None:
        spherical_octupoles = cartesian_to_spherical_octupole(octupoles)
        multipoles[:, 9:16] = spherical_octupoles

    return multipoles


def spherical_to_cartesian_dipole(
    mu_sph: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert spherical harmonic dipole to Cartesian.

    Parameters
    ----------
    mu_sph
        Spherical harmonic dipole array of shape (N, 3).
        Order: [Q10, Q11c, Q11s] = [z, x, y]

    Returns
    -------
    NDArray[np.float64]
        Cartesian dipole array of shape (N, 3) where columns are [x, y, z].
    """
    n_atoms = mu_sph.shape[0]
    cartesian = np.zeros((n_atoms, 3))

    # Q10 = μz  =>  μz = Q10
    # Q11c = μx =>  μx = Q11c
    # Q11s = μy =>  μy = Q11s
    cartesian[:, 0] = mu_sph[:, 1]  # μx = Q11c
    cartesian[:, 1] = mu_sph[:, 2]  # μy = Q11s
    cartesian[:, 2] = mu_sph[:, 0]  # μz = Q10

    return cartesian


def spherical_to_cartesian_quadrupole(
    q_sph: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert real spherical harmonic quadrupoles to a traceless Cartesian tensor.

    Inverse of :func:`cartesian_to_spherical_quadrupole` on the traceless
    subspace (the trace is not carried by the spherical harmonics)::

        M_zz = (2/3) Q20
        M_xx = -(1/3) Q20 + (1/sqrt(3)) Q22c
        M_yy = -(1/3) Q20 - (1/sqrt(3)) Q22c
        M_xy = Q22s / sqrt(3)
        M_xz = Q21c / sqrt(3)
        M_yz = Q21s / sqrt(3)

    Parameters
    ----------
    q_sph
        Spherical harmonic quadrupole array of shape (N, 5).
        Order: [Q20, Q21c, Q21s, Q22c, Q22s]

    Returns
    -------
    NDArray[np.float64]
        Cartesian quadrupole tensor of shape (N, 3, 3).
    """
    n_atoms = q_sph.shape[0]
    theta = np.zeros((n_atoms, 3, 3))

    sqrt3 = np.sqrt(3.0)

    for i in range(n_atoms):
        q20 = q_sph[i, 0]
        q21c = q_sph[i, 1]
        q21s = q_sph[i, 2]
        q22c = q_sph[i, 3]
        q22s = q_sph[i, 4]

        # M_zz = (2/3) Q20
        zz = (2.0 / 3.0) * q20

        # M_xz = Q21c / sqrt(3)
        xz = q21c / sqrt3

        # M_yz = Q21s / sqrt(3)
        yz = q21s / sqrt3

        # M_xy = Q22s / sqrt(3)
        xy = q22s / sqrt3

        # M_xx = -(1/3) Q20 + (1/sqrt(3)) Q22c
        xx = -(1.0 / 3.0) * q20 + q22c / sqrt3

        # M_yy = -(1/3) Q20 - (1/sqrt(3)) Q22c
        yy = -(1.0 / 3.0) * q20 - q22c / sqrt3

        theta[i, 0, 0] = xx
        theta[i, 1, 1] = yy
        theta[i, 2, 2] = zz
        theta[i, 0, 1] = theta[i, 1, 0] = xy
        theta[i, 0, 2] = theta[i, 2, 0] = xz
        theta[i, 1, 2] = theta[i, 2, 1] = yz

    return theta


def spherical_to_cartesian_octupole(
    o_sph: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert real spherical harmonic octupoles to a traceless Cartesian tensor.

    Inverse of :func:`cartesian_to_spherical_octupole` on the traceless
    subspace::

        M_zzz = (2/5) Q30
        M_xzz = 4/(5 sqrt(6)) Q31c
        M_yzz = 4/(5 sqrt(6)) Q31s
        M_xxz = -(1/5) Q30 + Q32c / sqrt(15)
        M_yyz = -(1/5) Q30 - Q32c / sqrt(15)
        M_xyz = Q32s / sqrt(15)
        M_xxx = -3/(5 sqrt(6)) Q31c + Q33c / sqrt(10)
        M_yyy = -3/(5 sqrt(6)) Q31s - Q33s / sqrt(10)
        M_xxy = -1/(5 sqrt(6)) Q31s + Q33s / sqrt(10)
        M_xyy = -1/(5 sqrt(6)) Q31c - Q33c / sqrt(10)

    Parameters
    ----------
    o_sph
        Spherical harmonic octupole array of shape (N, 7).
        Order: [Q30, Q31c, Q31s, Q32c, Q32s, Q33c, Q33s]

    Returns
    -------
    NDArray[np.float64]
        Cartesian octupole tensor of shape (N, 3, 3, 3).
    """
    n_atoms = o_sph.shape[0]
    omega = np.zeros((n_atoms, 3, 3, 3))

    sqrt6 = np.sqrt(6.0)
    sqrt10 = np.sqrt(10.0)
    sqrt15 = np.sqrt(15.0)

    for i in range(n_atoms):
        q30 = o_sph[i, 0]
        q31c = o_sph[i, 1]
        q31s = o_sph[i, 2]
        q32c = o_sph[i, 3]
        q32s = o_sph[i, 4]
        q33c = o_sph[i, 5]
        q33s = o_sph[i, 6]

        # M_zzz = (2/5) Q30
        zzz = (2.0 / 5.0) * q30

        # M_xzz = 4/(5 sqrt(6)) Q31c
        xzz = (4.0 / (5.0 * sqrt6)) * q31c

        # M_yzz = 4/(5 sqrt(6)) Q31s
        yzz = (4.0 / (5.0 * sqrt6)) * q31s

        # M_xxz = -(1/5) Q30 + Q32c / sqrt(15)
        xxz = -(1.0 / 5.0) * q30 + q32c / sqrt15

        # M_yyz = -(1/5) Q30 - Q32c / sqrt(15)
        yyz = -(1.0 / 5.0) * q30 - q32c / sqrt15

        # M_xyz = Q32s / sqrt(15)
        xyz = q32s / sqrt15

        # M_xxx = -3/(5 sqrt(6)) Q31c + Q33c / sqrt(10)
        xxx = -(3.0 / (5.0 * sqrt6)) * q31c + q33c / sqrt10

        # M_yyy = -3/(5 sqrt(6)) Q31s - Q33s / sqrt(10)
        yyy = -(3.0 / (5.0 * sqrt6)) * q31s - q33s / sqrt10

        # M_xxy = -1/(5 sqrt(6)) Q31s + Q33s / sqrt(10)
        xxy = -(1.0 / (5.0 * sqrt6)) * q31s + q33s / sqrt10

        # M_xyy = -1/(5 sqrt(6)) Q31c - Q33c / sqrt(10)
        xyy = -(1.0 / (5.0 * sqrt6)) * q31c - q33c / sqrt10

        # Fill in the symmetric tensor
        omega[i, 0, 0, 0] = xxx
        omega[i, 2, 2, 2] = zzz
        omega[i, 1, 1, 1] = yyy

        # xxy and permutations
        omega[i, 0, 0, 1] = omega[i, 0, 1, 0] = omega[i, 1, 0, 0] = xxy

        # xxz and permutations
        omega[i, 0, 0, 2] = omega[i, 0, 2, 0] = omega[i, 2, 0, 0] = xxz

        # xyy and permutations
        omega[i, 0, 1, 1] = omega[i, 1, 0, 1] = omega[i, 1, 1, 0] = xyy

        # xyz and permutations
        omega[i, 0, 1, 2] = omega[i, 0, 2, 1] = omega[i, 1, 0, 2] = xyz
        omega[i, 1, 2, 0] = omega[i, 2, 0, 1] = omega[i, 2, 1, 0] = xyz

        # xzz and permutations
        omega[i, 0, 2, 2] = omega[i, 2, 0, 2] = omega[i, 2, 2, 0] = xzz

        # yyz and permutations
        omega[i, 1, 1, 2] = omega[i, 1, 2, 1] = omega[i, 2, 1, 1] = yyz

        # yzz and permutations
        omega[i, 1, 2, 2] = omega[i, 2, 1, 2] = omega[i, 2, 2, 1] = yzz

    return omega


def spherical_to_cartesian_multipoles(
    multipoles: NDArray[np.float64],
    max_moment: int = 4,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
]:
    """Convert spherical harmonic multipoles to Cartesian representation.

    Parameters
    ----------
    multipoles
        Spherical harmonic multipole array of shape (N, n_components)
        where n_components = max_moment^2.
        Components are ordered as:
        - l=0: Q00 (index 0)
        - l=1: Q10, Q11c, Q11s (indices 1-3)
        - l=2: Q20, Q21c, Q21s, Q22c, Q22s (indices 4-8)
        - l=3: Q30, Q31c, Q31s, Q32c, Q32s, Q33c, Q33s (indices 9-15)
    max_moment
        Maximum multipole moment included in the input (1-4).
        1=charges, 2=+dipoles, 3=+quadrupoles, 4=+octupoles.

    Returns
    -------
    tuple
        A tuple of (charges, dipoles, quadrupoles, octupoles) where:
        - charges: array of shape (N,)
        - dipoles: array of shape (N, 3) or None if max_moment < 2
        - quadrupoles: array of shape (N, 3, 3) or None if max_moment < 3
        - octupoles: array of shape (N, 3, 3, 3) or None if max_moment < 4
    """
    # l=0: Monopole (charge)
    charges = multipoles[:, 0]

    # l=1: Dipole
    dipoles = None
    if max_moment >= 2:
        spherical_dipoles = multipoles[:, 1:4]
        dipoles = spherical_to_cartesian_dipole(spherical_dipoles)

    # l=2: Quadrupole
    quadrupoles = None
    if max_moment >= 3:
        spherical_quadrupoles = multipoles[:, 4:9]
        quadrupoles = spherical_to_cartesian_quadrupole(spherical_quadrupoles)

    # l=3: Octupole
    octupoles = None
    if max_moment >= 4:
        spherical_octupoles = multipoles[:, 9:16]
        octupoles = spherical_to_cartesian_octupole(spherical_octupoles)

    return charges, dipoles, quadrupoles, octupoles


def cartesian_multipoles_to_flat(
    charges: NDArray[np.float64],
    dipoles: NDArray[np.float64] | None = None,
    quadrupoles: NDArray[np.float64] | None = None,
    octupoles: NDArray[np.float64] | None = None,
    max_moment: int = 4,
) -> NDArray[np.float64]:
    """Flatten MBIS Cartesian multipoles to a 2D array.

    This keeps the Cartesian representation but flattens tensors.
    All unique components of symmetric tensors are stored.
    Quadrupoles are made traceless before storage.

    Parameters
    ----------
    charges
        MBIS charges of shape (N,) or (N, 1).
    dipoles
        MBIS dipoles of shape (N, 3), or None.
    quadrupoles
        MBIS quadrupoles of shape (N, 3, 3), or None. Will be made traceless.
    octupoles
        MBIS octupoles of shape (N, 3, 3, 3), or None.
    max_moment
        Maximum multipole moment to include (1-4).
        1=charges, 2=+dipoles, 3=+quadrupoles, 4=+octupoles.

    Returns
    -------
    NDArray[np.float64]
        Flattened Cartesian multipole array of shape (N, n_components).
        Components for each rank are stored in the following order:

        - l=0: q (1 component, index 0)
        - l=1: x, y, z (3 components, indices 1-3)
        - l=2: xx, xy, xz, yy, yz, zz (6 components, indices 4-9, traceless)
        - l=3: xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz
               (10 components, indices 10-19)

    Notes
    -----
    The total number of Cartesian components is:
    - max_moment=1: 1 (charges only)
    - max_moment=2: 1 + 3 = 4
    - max_moment=3: 1 + 3 + 6 = 10
    - max_moment=4: 1 + 3 + 6 + 10 = 20

    Quadrupoles are automatically made traceless (Tr(Q) = 0) before storage,
    as this is the physically meaningful form for multipole expansions.
    """
    charges = np.atleast_1d(charges.flatten())
    n_atoms = len(charges)

    # Calculate total Cartesian components: sum of (l+1)(l+2)/2 for l=0 to max-1
    # max_moment=1: l=0 only -> 1
    # max_moment=2: l=0,1 -> 1+3=4
    # max_moment=3: l=0,1,2 -> 1+3+6=10
    # max_moment=4: l=0,1,2,3 -> 1+3+6+10=20
    n_components = sum((ell + 1) * (ell + 2) // 2 for ell in range(max_moment))
    multipoles = np.zeros((n_atoms, n_components))

    # l=0: Monopole (charge) - 1 component
    multipoles[:, 0] = charges
    idx = 1

    # l=1: Dipole (x, y, z) - 3 components
    if max_moment >= 2 and dipoles is not None:
        multipoles[:, idx : idx + 3] = dipoles
    idx += 3

    # l=2: Quadrupole - 6 unique components (xx, xy, xz, yy, yz, zz)
    # Note: Make quadrupoles traceless before storing
    if max_moment >= 3 and quadrupoles is not None:
        for i in range(n_atoms):
            q = quadrupoles[i].copy()  # Copy to avoid modifying input
            # Make traceless: subtract trace/3 from diagonal elements
            trace = q[0, 0] + q[1, 1] + q[2, 2]
            q[0, 0] -= trace / 3.0
            q[1, 1] -= trace / 3.0
            q[2, 2] -= trace / 3.0
            multipoles[i, idx + 0] = q[0, 0]  # xx
            multipoles[i, idx + 1] = q[0, 1]  # xy
            multipoles[i, idx + 2] = q[0, 2]  # xz
            multipoles[i, idx + 3] = q[1, 1]  # yy
            multipoles[i, idx + 4] = q[1, 2]  # yz
            multipoles[i, idx + 5] = q[2, 2]  # zz
    idx += 6

    # l=3: Octupole - 10 unique components
    # Order: xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz
    if max_moment >= 4 and octupoles is not None:
        for i in range(n_atoms):
            o = octupoles[i]
            multipoles[i, idx + 0] = o[0, 0, 0]  # T_xxx
            multipoles[i, idx + 1] = o[0, 0, 1]  # xxy
            multipoles[i, idx + 2] = o[0, 0, 2]  # xxz
            multipoles[i, idx + 3] = o[0, 1, 1]  # xyy
            multipoles[i, idx + 4] = o[0, 1, 2]  # xyz
            multipoles[i, idx + 5] = o[0, 2, 2]  # xzz
            multipoles[i, idx + 6] = o[1, 1, 1]  # yyy
            multipoles[i, idx + 7] = o[1, 1, 2]  # yyz
            multipoles[i, idx + 8] = o[1, 2, 2]  # yzz
            multipoles[i, idx + 9] = o[2, 2, 2]  # zzz

    return multipoles


def flat_to_cartesian_multipoles(
    multipoles: NDArray[np.float64],
    max_moment: int = 4,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
]:
    """Unflatten Cartesian multipoles from a 2D array back to tensor form.

    This is the inverse of cartesian_multipoles_to_flat.

    Parameters
    ----------
    multipoles
        Flattened Cartesian multipole array of shape (N, n_components).
        Components for each rank are stored in the following order:

        - l=0: q (1 component, index 0)
        - l=1: x, y, z (3 components, indices 1-3)
        - l=2: xx, xy, xz, yy, yz, zz (6 components, indices 4-9)
        - l=3: xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz
               (10 components, indices 10-19)
    max_moment
        Maximum multipole moment included in the input (1-4).
        1=charges, 2=charges+dipoles, 3=charges+dipoles+quadrupoles,
        4=charges+dipoles+quadrupoles+octupoles.

    Returns
    -------
    tuple
        A tuple of (charges, dipoles, quadrupoles, octupoles) where:
        - charges: array of shape (N,)
        - dipoles: array of shape (N, 3) or None if max_moment < 2
        - quadrupoles: array of shape (N, 3, 3) or None if max_moment < 3
        - octupoles: array of shape (N, 3, 3, 3) or None if max_moment < 4
    """
    n_atoms = multipoles.shape[0]

    # l=0: Monopole (charge) - 1 component
    charges = multipoles[:, 0]
    idx = 1

    # l=1: Dipole (x, y, z) - 3 components
    dipoles = None
    if max_moment >= 2:
        dipoles = multipoles[:, idx : idx + 3]
    idx += 3

    # l=2: Quadrupole - 6 unique components (xx, xy, xz, yy, yz, zz)
    quadrupoles = None
    if max_moment >= 3:
        quadrupoles = np.zeros((n_atoms, 3, 3))
        for i in range(n_atoms):
            quadrupoles[i, 0, 0] = multipoles[i, idx + 0]  # xx
            quadrupoles[i, 0, 1] = quadrupoles[i, 1, 0] = multipoles[i, idx + 1]  # xy
            quadrupoles[i, 0, 2] = quadrupoles[i, 2, 0] = multipoles[i, idx + 2]  # xz
            quadrupoles[i, 1, 1] = multipoles[i, idx + 3]  # yy
            quadrupoles[i, 1, 2] = quadrupoles[i, 2, 1] = multipoles[i, idx + 4]  # yz
            quadrupoles[i, 2, 2] = multipoles[i, idx + 5]  # zz
    idx += 6

    # l=3: Octupole - 10 unique components
    # Order: xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz
    octupoles = None
    if max_moment >= 4:
        octupoles = np.zeros((n_atoms, 3, 3, 3))
        for i in range(n_atoms):
            octupoles[i, 0, 0, 0] = multipoles[i, idx + 0]  # T_xxx
            xxy = multipoles[i, idx + 1]  # xxy
            xxz = multipoles[i, idx + 2]  # xxz
            xyy = multipoles[i, idx + 3]  # xyy
            xyz = multipoles[i, idx + 4]  # xyz
            xzz = multipoles[i, idx + 5]  # xzz
            yyy = multipoles[i, idx + 6]  # yyy
            yyz = multipoles[i, idx + 7]  # yyz
            yzz = multipoles[i, idx + 8]  # yzz
            zzz = multipoles[i, idx + 9]  # zzz

            # Fill in all permutations
            octupoles[i, 0, 0, 1] = octupoles[i, 0, 1, 0] = octupoles[i, 1, 0, 0] = xxy
            octupoles[i, 0, 0, 2] = octupoles[i, 0, 2, 0] = octupoles[i, 2, 0, 0] = xxz
            octupoles[i, 0, 1, 1] = octupoles[i, 1, 0, 1] = octupoles[i, 1, 1, 0] = xyy
            octupoles[i, 0, 1, 2] = octupoles[i, 0, 2, 1] = octupoles[i, 1, 0, 2] = xyz
            octupoles[i, 1, 2, 0] = octupoles[i, 2, 0, 1] = octupoles[i, 2, 1, 0] = xyz
            octupoles[i, 0, 2, 2] = octupoles[i, 2, 0, 2] = octupoles[i, 2, 2, 0] = xzz
            octupoles[i, 1, 1, 1] = yyy
            octupoles[i, 1, 1, 2] = octupoles[i, 1, 2, 1] = octupoles[i, 2, 1, 1] = yyz
            octupoles[i, 1, 2, 2] = octupoles[i, 2, 1, 2] = octupoles[i, 2, 2, 1] = yzz
            octupoles[i, 2, 2, 2] = zzz

    return charges, dipoles, quadrupoles, octupoles
