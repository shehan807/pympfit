import numpy as np
import pytest
from openff.recharge.utilities.molecule import smiles_to_molecule
from openff.units import unit

from pympfit import MBISSettings


@pytest.fixture
def default_mbis_settings():
    """Default MBIS settings used by test_mbis.py input generation tests."""
    return MBISSettings()


class TestPsi4MBISGenerator:
    """Test Psi4MBISGenerator and verify correct input generated from jinja template."""

    @pytest.mark.parametrize(
        "compute_mp, expected_mbis_section",
        [
            (
                True,
                [
                    "d_convergence 8",
                    "e_convergence 8",
                    "dft_radial_points 99",
                    "dft_spherical_points 590",
                    "guess sad",
                    "mbis_d_convergence 9",
                    "mbis_radial_points 99",
                    "mbis_spherical_points 590",
                    "max_radial_moment 4",
                    "}",
                    "",
                    "# Calculate the wavefunction",
                    "energy, wfn = energy('pbe0', return_wfn=True)",
                    "# Run OEPROP",
                    "oeprop(",
                    "    wfn,",
                    "    'mbis_charges',",
                    ")",
                    "",
                    "# Save final geometry",
                    "mol.save_xyz_file('final-geometry.xyz', 1)",
                    "",
                    "import numpy as np",
                    "mbis_charges = wfn.variable('MBIS CHARGES')",
                    "np.save('mbis_charges.npy', mbis_charges)",
                    "# Need to ensure max_radial_moment is > 1",
                    "mbis_dipoles = wfn.variable('MBIS DIPOLES')",
                    "np.save('mbis_dipoles.npy', mbis_dipoles)",
                    "mbis_quadrupoles = wfn.variable('MBIS QUADRUPOLES')",
                    "np.save('mbis_quadrupoles.npy', mbis_quadrupoles)",
                    "mbis_octupoles = wfn.variable('MBIS OCTUPOLES')",
                    "np.save('mbis_octupoles.npy', mbis_octupoles)",
                ],
            ),
            (
                False,
                [
                    "}",
                    "",
                    "# Calculate the wavefunction",
                    "energy, wfn = energy('pbe0', return_wfn=True)",
                    "",
                    "# Save final geometry",
                    "mol.save_xyz_file('final-geometry.xyz', 1)",
                    "",
                    "import numpy as np",
                ],
            ),
        ],
    )
    def test_generate_mbis_input_base(
        self, default_mbis_settings, compute_mp, expected_mbis_section
    ):
        """Test that correct input is generated from the jinja template."""
        pytest.importorskip("psi4")
        from pympfit.mbis.psi4 import Psi4MBISGenerator

        # Create a closed shell molecule
        molecule = smiles_to_molecule("[Cl-]")
        conformer = np.array([[0.0, 0.0, 0.0]]) * unit.angstrom

        input_contents = Psi4MBISGenerator._generate_input(
            molecule,
            conformer,
            default_mbis_settings,
            minimize=False,
            compute_mp=compute_mp,
        )

        expected_output = "\n".join(
            [
                "memory 500 MiB",
                "",
                "molecule mol {",
                "  noreorient",
                "  nocom",
                "  -1 1",
                "  Cl  0.000000000  0.000000000  0.000000000",
                "}",
                "",
                "set {",
                "  basis def2-SVP",
                *expected_mbis_section,
            ]
        )

        assert expected_output == input_contents

    @pytest.mark.parametrize(
        "mbis_settings_kwargs, expected_mbis_settings, expected_method",
        [
            # Default settings
            (
                {},
                [
                    "  basis def2-SVP",
                    "d_convergence 8",
                    "e_convergence 8",
                    "dft_radial_points 99",
                    "dft_spherical_points 590",
                    "guess sad",
                    "mbis_d_convergence 9",
                    "mbis_radial_points 99",
                    "mbis_spherical_points 590",
                    "max_radial_moment 4",
                ],
                "pbe0",
            ),
            # Custom settings
            (
                {
                    "basis": "6-31G*",
                    "method": "hf",
                    "e_convergence": 10,
                    "d_convergence": 10,
                    #  purely for testing
                    "dft_radial_points": 75,
                    #  purely for testing
                    "dft_spherical_points": 302,
                    #  purely for testing
                    "max_radial_moment": 2,
                    "max_moment": 2,
                    "limit": 2,
                    "mbis_d_convergence": 8,
                    "mbis_radial_points": 75,
                    "mbis_spherical_points": 302,
                    "mpfit_inner_radius": 10.0,
                    "mpfit_outer_radius": 15.0,
                    "mpfit_atom_radius": 3.5,
                },
                [
                    "  basis 6-31G*",
                    "d_convergence 10",
                    "e_convergence 10",
                    #  purely for testing
                    "dft_radial_points 75",
                    #  purely for testing
                    "dft_spherical_points 302",
                    "guess sad",
                    "mbis_d_convergence 8",
                    "mbis_radial_points 75",
                    "mbis_spherical_points 302",
                    "max_radial_moment 2",
                ],
                "hf",
            ),
        ],
    )
    def test_generate_input_mbis_settings(
        self, mbis_settings_kwargs, expected_mbis_settings, expected_method
    ):
        """Test that MBIS settings are correctly applied to the template."""
        pytest.importorskip("psi4")
        from pympfit import MBISSettings
        from pympfit.mbis.psi4 import Psi4MBISGenerator

        settings = MBISSettings(**mbis_settings_kwargs)

        molecule = smiles_to_molecule("[Cl-]")
        conformer = np.array([[0.0, 0.0, 0.0]]) * unit.angstrom

        input_contents = Psi4MBISGenerator._generate_input(
            molecule, conformer, settings, minimize=False, compute_mp=True
        )

        # Check that the expected settings appear in the input
        for expected_line in expected_mbis_settings:
            assert (
                expected_line in input_contents
            ), f"Expected '{expected_line}' not found in:\n{input_contents}"

        # Check the method is correct
        assert f"energy('{expected_method}'" in input_contents

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"limit": 4, "max_moment": 3, "max_radial_moment": 4},
            {"limit": 3, "max_moment": 4, "max_radial_moment": 3},
        ],
    )
    def test_settings_reject_inconsistent_moments(self, kwargs):
        """Moments above max_radial_moment would be read back as zeros."""
        with pytest.raises(ValueError, match="max_radial_moment"):
            MBISSettings(**kwargs)

    @pytest.mark.parametrize("minimize, n_threads", [(True, 1), (False, 1), (False, 2)])
    def test_generate(self, minimize, n_threads):
        """Perform a test run of Psi4 MBIS."""
        pytest.importorskip("psi4")
        from pympfit import MBISSettings
        from pympfit.mbis.psi4 import Psi4MBISGenerator

        # Define the settings to use
        settings = MBISSettings()

        molecule = smiles_to_molecule("C")
        input_conformer = (
            np.array(
                [
                    [-0.0000658, -0.0000061, 0.0000215],
                    [-0.0566733, 1.0873573, -0.0859463],
                    [0.6194599, -0.3971111, -0.8071615],
                    [-1.0042799, -0.4236047, -0.0695677],
                    [0.4415590, -0.2666354, 0.9626540],
                ]
            )
            * unit.angstrom
        )

        output_conformer, mp = Psi4MBISGenerator.generate(
            molecule,
            input_conformer,
            settings,
            minimize=minimize,
            n_threads=n_threads,
        )

        n_atoms = 5  # methane: 1 C + 4 H
        # Number of components depends on max_moment (what we load),
        # not max_radial_moment (what Psi4 computes)
        # For spherical format: sum of (2*l + 1) for l=0 to max_moment-1
        # max_moment=3 (default): 1 + 3 + 5 = 9 components
        n_components = sum(2 * l + 1 for l in range(settings.max_moment))

        assert mp.shape == (n_atoms, n_components)
        assert output_conformer.shape == input_conformer.shape
        assert np.allclose(output_conformer, input_conformer) != minimize

    def test_generate_no_properties(self):
        """Test that multipoles are None when compute_mp=False."""
        pytest.importorskip("psi4")
        from pympfit import MBISSettings
        from pympfit.mbis.psi4 import Psi4MBISGenerator

        settings = MBISSettings()

        molecule = smiles_to_molecule("C")
        input_conformer = (
            np.array(
                [
                    [-0.0000658, -0.0000061, 0.0000215],
                    [-0.0566733, 1.0873573, -0.0859463],
                    [0.6194599, -0.3971111, -0.8071615],
                    [-1.0042799, -0.4236047, -0.0695677],
                    [0.4415590, -0.2666354, 0.9626540],
                ]
            )
            * unit.angstrom
        )

        _, mp = Psi4MBISGenerator.generate(
            molecule,
            input_conformer,
            settings,
            minimize=False,
            compute_mp=False,
        )

        assert mp is None


class TestMultipoleTransform:
    """Test Cartesian to spherical harmonic multipole transformations."""

    def test_cartesian_to_spherical_dipole(self):
        """Test dipole transform: Cartesian (x,y,z) -> spherical (Q10,Q11c,Q11s)."""
        from pympfit.mbis.multipole_transform import cartesian_to_spherical_dipole

        # Test case: single atom with known dipole
        # Cartesian: [x, y, z] = [1.0, 2.0, 3.0]
        # Expected spherical: [Q10, Q11c, Q11s] = [z, x, y] = [3.0, 1.0, 2.0]
        mu_cart = np.array([[1.0, 2.0, 3.0]])
        mu_sph = cartesian_to_spherical_dipole(mu_cart)

        expected = np.array([[3.0, 1.0, 2.0]])
        np.testing.assert_allclose(mu_sph, expected, rtol=1e-10)

    def test_cartesian_to_spherical_dipole_multi_atom(self):
        """Test dipole transformation for multiple atoms."""
        from pympfit.mbis.multipole_transform import cartesian_to_spherical_dipole

        mu_cart = np.array(
            [
                [1.0, 0.0, 0.0],  # x-only dipole
                [0.0, 1.0, 0.0],  # y-only dipole
                [0.0, 0.0, 1.0],  # z-only dipole
            ]
        )
        mu_sph = cartesian_to_spherical_dipole(mu_cart)

        # [Q10, Q11c, Q11s] = [z, x, y]
        expected = np.array(
            [
                [0.0, 1.0, 0.0],  # Q10=0, Q11c=1, Q11s=0
                [0.0, 0.0, 1.0],  # Q10=0, Q11c=0, Q11s=1
                [1.0, 0.0, 0.0],  # Q10=1, Q11c=0, Q11s=0
            ]
        )
        np.testing.assert_allclose(mu_sph, expected, rtol=1e-10)

    def test_cartesian_to_spherical_matches_solid_harmonics(self):
        """Forward conversion must reproduce Q_lm = sum_i q_i R_lm(r_i).

        Builds raw (non-traceless) Cartesian moments from random point charges
        and checks the converted spherical multipoles against the regular solid
        harmonics the MPFIT fit targets
        (``pympfit.mpfit.core._regular_solid_harmonic``), for every l=2 and l=3
        component rather than only a round trip.
        """
        from pympfit.mbis.multipole_transform import (
            cartesian_to_spherical_octupole,
            cartesian_to_spherical_quadrupole,
        )
        from pympfit.mpfit.core import _regular_solid_harmonic

        rng = np.random.default_rng(2024)
        q = rng.uniform(-1.0, 1.0, size=6)
        r = rng.uniform(-2.0, 2.0, size=(6, 3))
        x, y, z = r[:, 0], r[:, 1], r[:, 2]

        # Raw Cartesian moments: M_ab = sum q a b ; M_abc = sum q a b c.
        m2 = np.einsum("i,ia,ib->ab", q, r, r)[None]
        m3 = np.einsum("i,ia,ib,ic->abc", q, r, r, r)[None]

        def ref(l, m, cs):
            return q @ _regular_solid_harmonic(l, m, cs, x, y, z)

        expected_quad = np.array(
            [ref(2, 0, 0), ref(2, 1, 0), ref(2, 1, 1), ref(2, 2, 0), ref(2, 2, 1)]
        )
        expected_octo = np.array(
            [
                ref(3, 0, 0),
                ref(3, 1, 0),
                ref(3, 1, 1),
                ref(3, 2, 0),
                ref(3, 2, 1),
                ref(3, 3, 0),
                ref(3, 3, 1),
            ]
        )

        np.testing.assert_allclose(
            cartesian_to_spherical_quadrupole(m2)[0], expected_quad, atol=1e-12
        )
        np.testing.assert_allclose(
            cartesian_to_spherical_octupole(m3)[0], expected_octo, atol=1e-12
        )

    def test_cartesian_to_spherical_multipoles_combined(self):
        """Test combined multipole transformation produces correct shape."""
        from pympfit.mbis.multipole_transform import cartesian_to_spherical_multipoles

        n_atoms = 3
        charges = np.array([0.5, -0.25, -0.25])
        rng = np.random.default_rng(42)
        dipoles = rng.standard_normal((n_atoms, 3))
        quadrupoles = rng.standard_normal((n_atoms, 3, 3))
        octupoles = rng.standard_normal((n_atoms, 3, 3, 3))

        mp = cartesian_to_spherical_multipoles(
            charges=charges,
            dipoles=dipoles,
            quadrupoles=quadrupoles,
            octupoles=octupoles,
            max_moment=4,
        )

        # Shape should be (n_atoms, max_moment^2) = (3, 16)
        assert mp.shape == (n_atoms, 16)

        # Charges should be preserved in first column
        np.testing.assert_allclose(mp[:, 0], charges, rtol=1e-10)

    def test_cartesian_to_spherical_to_cartesian_multipoles(self):
        """Test round-trip conversion preserves data.

        Note: Quadrupoles and octupoles must be traceless for the round-trip
        to work, as spherical harmonics only encode the traceless components.
        """
        from pympfit.mbis.multipole_transform import (
            cartesian_to_spherical_multipoles,
            spherical_to_cartesian_multipoles,
        )

        rng = np.random.default_rng(42)
        n_atoms = 3
        charges = np.array([0.5, -0.25, -0.25])
        dipoles = rng.standard_normal((n_atoms, 3))

        # Create symmetric traceless quadrupoles
        quadrupoles = np.zeros((n_atoms, 3, 3))
        for i in range(n_atoms):
            q = rng.standard_normal((3, 3))
            q = (q + q.T) / 2  # symmetrize
            trace = np.trace(q) / 3.0
            q -= trace * np.eye(3)  # make traceless
            quadrupoles[i] = q

        # Create symmetric traceless octupoles
        # For octupoles, the tracelessness condition is more complex:
        # sum over any contracted index pair gives zero
        octupoles = np.zeros((n_atoms, 3, 3, 3))
        for i in range(n_atoms):
            # Build a traceless symmetric octupole by construction
            # Use the 7 independent components and their relationships
            # Start with unique components and make symmetric
            vals = rng.standard_normal(10)  # 10 unique symmetric components
            # 10 unique components: x^3, x^2y, x^2z, xy^2, xyz, xz^2,
            # y^3, y^2z, yz^2, z^3
            xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz = vals

            # For traceless: contract on first two indices = 0
            # O_iik = 0 for all k => xxx + xyy + xzz = 0, xxy + yyy + yzz = 0,
            # xxz + yyz + zzz = 0
            # Solve: xzz = -xxx - xyy, yzz = -xxy - yyy, zzz = -xxz - yyz
            xzz = -xxx - xyy
            yzz = -xxy - yyy
            zzz = -xxz - yyz

            o = octupoles[i]
            o[0, 0, 0] = xxx
            o[2, 2, 2] = zzz
            o[1, 1, 1] = yyy

            # xxy and permutations
            o[0, 0, 1] = o[0, 1, 0] = o[1, 0, 0] = xxy
            # xxz and permutations
            o[0, 0, 2] = o[0, 2, 0] = o[2, 0, 0] = xxz
            # xyy and permutations
            o[0, 1, 1] = o[1, 0, 1] = o[1, 1, 0] = xyy
            # xyz and permutations
            o[0, 1, 2] = o[0, 2, 1] = o[1, 0, 2] = xyz
            o[1, 2, 0] = o[2, 0, 1] = o[2, 1, 0] = xyz
            # xzz and permutations
            o[0, 2, 2] = o[2, 0, 2] = o[2, 2, 0] = xzz
            # yyz and permutations
            o[1, 1, 2] = o[1, 2, 1] = o[2, 1, 1] = yyz
            # yzz and permutations
            o[1, 2, 2] = o[2, 1, 2] = o[2, 2, 1] = yzz

        # Convert to spherical
        mp = cartesian_to_spherical_multipoles(
            charges=charges,
            dipoles=dipoles,
            quadrupoles=quadrupoles,
            octupoles=octupoles,
            max_moment=4,
        )

        # Shape should be (n_atoms, max_moment^2) = (3, 16)
        assert mp.shape == (n_atoms, 16)

        # Convert back to Cartesian
        (
            charges_rt,
            dipoles_rt,
            quadrupoles_rt,
            octupoles_rt,
        ) = spherical_to_cartesian_multipoles(mp, max_moment=4)

        # Verify round-trip preserves data
        np.testing.assert_allclose(charges_rt, charges, rtol=1e-10)
        assert dipoles_rt is not None
        assert quadrupoles_rt is not None
        assert octupoles_rt is not None
        np.testing.assert_allclose(dipoles_rt, dipoles, rtol=1e-10)
        np.testing.assert_allclose(quadrupoles_rt, quadrupoles, rtol=1e-10)
        np.testing.assert_allclose(octupoles_rt, octupoles, rtol=1e-10)

    def test_cartesian_multipoles_to_flat(self):
        """Test flattened Cartesian format produces correct shape."""
        from pympfit.mbis.multipole_transform import cartesian_multipoles_to_flat

        n_atoms = 2
        charges = np.array([1.0, -1.0])
        dipoles = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        rng = np.random.default_rng(42)
        quadrupoles = rng.standard_normal((n_atoms, 3, 3))
        octupoles = rng.standard_normal((n_atoms, 3, 3, 3))

        mp = cartesian_multipoles_to_flat(
            charges=charges,
            dipoles=dipoles,
            quadrupoles=quadrupoles,
            octupoles=octupoles,
            max_moment=4,
        )

        # Shape: 1 (charge) + 3 (dipole) + 6 (quadrupole) + 10 (octupole) = 20
        assert mp.shape == (n_atoms, 20)

        # Charges should be in first column
        np.testing.assert_allclose(mp[:, 0], charges, rtol=1e-10)

        # Dipoles should be in columns 1-3 (x, y, z order)
        np.testing.assert_allclose(mp[:, 1:4], dipoles, rtol=1e-10)


if __name__ == "__main__":
    pytest.main([__file__])
