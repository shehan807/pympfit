<div align="center">

<img src="docs/_static/pympfit_logo.png" alt="PyMPFIT" width="400">

[![PyPI version](https://img.shields.io/pypi/v/pympfit.svg)](https://pypi.org/project/pympfit/)
[![GitHub Actions Build Status](https://github.com/shehan807/pympfit/actions/workflows/ci.yaml/badge.svg)](https://github.com/shehan807/pympfit/actions/workflows/ci.yaml)
[![codecov](https://codecov.io/gh/shehan807/pympfit/branch/main/graph/badge.svg)](https://codecov.io/gh/shehan807/pympfit)
[![Documentation Status](https://readthedocs.org/projects/pympfit/badge/?version=latest)](https://pympfit.readthedocs.io/en/latest/?badge=latest)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20417501.svg)](https://doi.org/10.5281/zenodo.20417501)
[![Python versions](https://img.shields.io/pypi/pyversions/pympfit.svg)](https://pypi.org/project/pympfit/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Documentation](https://pympfit.readthedocs.io/) | [PyPI](https://pypi.org/project/pympfit/) | [GitHub](https://github.com/shehan807/pympfit)

</div>

PyMPFIT is a free, open-source software for performing partial atomic charge fitting to distributed multipoles. The multipoles can come from either the Gaussian distributed multipole analysis (GDMA) or minimal basis iterative stockholder (MBIS) partitioning. Features include:

* Built on open-source libraries: [OpenFF Recharge](https://github.com/openforcefield/openff-recharge), [OpenFF Toolkit](https://github.com/openforcefield/openff-toolkit), and [NumPy](https://numpy.org/)
* Direct interface to [Psi4](https://psicode.org/) for both [GDMA](https://github.com/psi4/gdma) and native MBIS multipoles, and from wavefunctions stored within [QCFractal](https://github.com/MolSSI/QCFractal) (i.e., [QCArchive](https://qcarchive.molssi.org/))
* Constrained MBIS (cMBIS) charges that reproduce the molecular dipole exactly
* Generating multipole moments for multi-conformer molecules
* An SQLite database backend for efficient high-throughput scaling
* Bayesian methods ([Pyro](https://pyro.ai/)) for flexible virtual site fitting

## Installation

### Dependencies

PyMPFIT depends on [OpenFF](https://openforcefield.org/) packages and [Psi4](https://psicode.org/)/[GDMA](https://github.com/psi4/gdma), which are distributed via conda-forge. *Works with conda, mamba, or micromamba.*

```bash
conda create -n pympfit python=3.12 openff-recharge openff-interchange openff-utilities psi4 pygdma -c conda-forge -y
conda activate pympfit
```

### Install

```bash
pip install pympfit
```

PyMPFIT itself is pure Python, but Psi4 and GDMA are not on PyPI, so set up the conda environment above first. The conda-forge builds cover Linux and macOS (use WSL on Windows).

### Optional: Bayesian Virtual Site Fitting

```bash
pip install pyro-ppl arviz matplotlib sphericart-torch
```

### Development Installation

```bash
git clone https://github.com/shehan807/pympfit.git
cd pympfit
pip install -e ".[test]"
```

## Quick Example

```python
import numpy as np
from openff.toolkit import Molecule
from openff.recharge.utilities.molecule import extract_conformers
from pympfit import (
    GDMASettings, Psi4GDMAGenerator, MoleculeGDMARecord,
    MPFITSVDSolver, generate_mpfit_charge_parameter,
)

# Create molecule
molecule = Molecule.from_smiles("CCO")
molecule.generate_conformers(n_conformers=1)
[conformer] = extract_conformers(molecule)

# Compute multipoles via Psi4/GDMA (runs a QM calculation; the first call takes a minute or two)
settings = GDMASettings(method="pbe0", basis="def2-SVP", limit=4)
coords, multipoles = Psi4GDMAGenerator.generate(
    molecule, conformer, settings, minimize=True
)

# Fit partial charges to multipoles
record = MoleculeGDMARecord.from_molecule(molecule, coords, multipoles, settings)
charges = generate_mpfit_charge_parameter([record], MPFITSVDSolver())

print(f"MPFIT SMILES         : {charges.smiles}")
print(f"MPFIT CHARGES        : {np.round(charges.value, 4)}")
```

Output:

```
MPFIT SMILES         : [C:1]([C:2]([O:3][H:9])([H:7])[H:8])([H:4])([H:5])[H:6]
MPFIT CHARGES        : [ 0.3423  0.6075 -0.6408 -0.1108 -0.1225 -0.1137 -0.1285 -0.1539  0.3204]
```

See [`examples/tutorials/quickstart.py`](examples/tutorials/quickstart.py) for more.

### MBIS multipoles

MBIS works the same way. Use the MBIS classes in place of the GDMA ones, then either take the raw MBIS charges directly or refit them with MPFIT (this snippet continues from the Quick Example above, reusing `molecule` and `conformer`):

```python
from pympfit import (
    MBISSettings, Psi4MBISGenerator, MoleculeMBISRecord, extract_mbis_charges,
)

mbis_settings = MBISSettings(method="pbe0", basis="def2-SVP")
coords, multipoles = Psi4MBISGenerator.generate(
    molecule, conformer, mbis_settings, minimize=True
)
record = MoleculeMBISRecord.from_molecule(molecule, coords, multipoles, mbis_settings)

# raw MBIS charges straight from Psi4:
charges = extract_mbis_charges(record)
# or refit point charges to the MBIS multipoles:
charges = generate_mpfit_charge_parameter([record], MPFITSVDSolver())
```

A runnable version is in [`examples/mbis-charges.py`](examples/mbis-charges.py).

### Constrained MBIS (cMBIS)

cMBIS constrains the MBIS atomic charges to reproduce the molecular dipole exactly (Mikkelsen & Jensen, *JCTC* 2025, 21, 1179), where plain MBIS charges tend to overpolarize it. The charges come straight from the generator (this snippet reuses `molecule` and `conformer` from the Quick Example):

```python
from pympfit import CMBISSettings, generate_cmbis_charge_parameter

cmbis_settings = CMBISSettings(method="pbe0", basis="def2-SVP")
charges = generate_cmbis_charge_parameter(molecule, conformer, cmbis_settings)
```

A runnable version is in [`examples/cmbis-charges.py`](examples/cmbis-charges.py).

## Testing

```bash
pip install -e ".[test]"
pytest
```

## Contributing and support

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) to get started, and [SUPPORT.md](SUPPORT.md) if you have a question or run into a problem.

## Citation

If PyMPFIT is useful in your work, please cite the archived release via its [Zenodo DOI](https://doi.org/10.5281/zenodo.20417501); a JOSS paper is in preparation. A machine-readable [`CITATION.cff`](CITATION.cff) is also provided.

## License

The main package is released under the [MIT license](LICENSE).

## Copyright

Copyright (c) 2026, Shehan M. Parmar

### Acknowledgements

Project based on the [Computational Molecular Science Python Cookiecutter](https://github.com/molssi/cookiecutter-cms) version 1.11.
