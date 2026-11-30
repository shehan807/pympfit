Developer Guide
===============

This page covers how to set up a development environment and run the test suite.
For contribution guidelines and the code of conduct, see ``CONTRIBUTING.md`` and
``CODE_OF_CONDUCT.md`` in the repository root.

Environment
-----------

Create the conda environment with the quantum chemistry dependencies, then install
PyMPFIT in editable mode with the test extras:

.. code-block:: bash

   conda create -n pympfit python=3.12 openff-recharge openff-interchange openff-utilities psi4 pygdma -c conda-forge -y
   conda activate pympfit

   git clone https://github.com/shehan807/pympfit.git
   cd pympfit
   pip install -e ".[test]"

Running the tests
-----------------

.. code-block:: bash

   pytest

Add ``--cov=pympfit`` for a coverage report:

.. code-block:: bash

   pytest --cov=pympfit

Linting
-------

Formatting and linting are handled by ``ruff`` via pre-commit. Install the hooks once
and they will run on each commit:

.. code-block:: bash

   pip install pre-commit
   pre-commit install
   pre-commit run --all-files
