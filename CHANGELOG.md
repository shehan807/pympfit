# Changelog

All notable changes to PyMPFIT are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- MBIS distributed-multipole support: `Psi4MBISGenerator`, `MBISSettings`,
  `MoleculeMBISRecord`, and a `MoleculeMBISStore`, alongside the existing GDMA path.
- A top-level `pympfit.electrostatics` subpackage for Cartesian multipole evaluation.
- `extract_mbis_charges()` for raw MBIS charges.
- Contribution, support, and security guidelines; GitHub issue templates; this changelog.

### Changed
- The GDMA store now saves the MPFIT fitting radii (`mpfit_inner_radius`,
  `mpfit_outer_radius`, `mpfit_atom_radius`), which it previously dropped. This bumps
  the GDMA database version to 2, so stores created with 1.x must be regenerated.
- New `GDMASettings` defaults: `mpfit_atom_radius=6.0` Bohr (was 3.0), and `switch` is
  now chosen from the basis set when not given: `0.0` (standard DMA for all primitive
  pairs) for basis sets without diffuse functions such as the default def2-SVP, and `4.0`
  (the previous default) for augmented or diffuse sets (`aug-`/`jun-`-cc-pVXZ, Pople `+`,
  def2-…D), where standard DMA gives unstable multipoles. Setting `switch=0` with a diffuse
  basis now warns. On a 299-molecule benchmark (openff, ZINC and SPICE; PBE0/def2-SVP) the
  new defaults reduce the median ESP RMSE of MPFIT/GDMA charges from 4.23 to 1.38 kcal/mol
  and the molecular dipole error from 20% to 2%. Pass `switch=4.0, mpfit_atom_radius=3.0`
  explicitly to reproduce 1.x charges. `MBISSettings` defaults are unchanged.

### Fixed
- Dropped the obsolete `libint=2.9` pin, which forced an old Psi4 build incompatible
  with current `einsums` and broke `import psi4` on Linux and macOS; corrected the
  install instructions to match.
- Documentation fixes: the `getting_started` install block, the `user_guide` `radius`
  example, and the `Psi4GDMAGenerator._generate_input` docstring parameters.

## [1.0.0] - 2026-02-04

First public release on PyPI. Multipole-based partial-charge fitting from Gaussian
Distributed Multipole Analysis (GDMA) data, with multi-molecule constrained fitting,
virtual sites, and Bayesian inference of virtual-site charges and geometries.

[Unreleased]: https://github.com/shehan807/pympfit/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/shehan807/pympfit/releases/tag/v1.0.0
