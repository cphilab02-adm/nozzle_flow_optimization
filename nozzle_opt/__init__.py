"""nozzle_opt: adjoint-based shape optimization of axisymmetric nozzles in JAX.

Importing this package switches JAX to 64-bit floats. Newton's method and the
discrete adjoint both need float64 to converge cleanly, so every module assumes it.
"""

import jax

jax.config.update("jax_enable_x64", True)
