pympfit.exceptions
=========================

.. automodule:: pympfit.exceptions
   :members:
   :undoc-members:
   :show-inheritance:

Error handling
--------------

All PyMPFIT-specific errors subclass :class:`~pympfit.exceptions.PympfitError`, so a
single ``except`` clause can catch them all. The MPFIT solvers raise
:class:`~pympfit.mpfit.solvers.MPFITSolverError` when a fit fails to converge; the
message carries the optimizer ``status``, iteration count, and final objective value.

.. code-block:: python

   from pympfit import generate_mpfit_charge_parameter
   from pympfit.exceptions import PympfitError

   try:
       charges = generate_mpfit_charge_parameter(records, solver)
   except PympfitError as error:
       print(f"charge fitting failed: {error}")
