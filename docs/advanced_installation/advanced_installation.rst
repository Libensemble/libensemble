Advanced Installation
=====================

:doc:`pip <advanced_installation_pip>` || :doc:`uv <advanced_installation_uv>` || :doc:`pixi <advanced_installation_pixi>` || :doc:`conda <advanced_installation_conda>` || :doc:`Spack <advanced_installation_spack>`

libEnsemble can be installed from ``pip``, ``uv``, ``pixi``, ``Conda``, or ``Spack``.

libEnsemble requires the following dependencies, which are typically
automatically installed alongside libEnsemble:

* Python_       ``>= 3.13``
* NumPy_        ``>= 2.3.0``
* psutil_
* `pydantic`_   ``>= 2, < 3``
* gest-api_

Python and NumPy minimum versions follow the `Scientific Python SPEC 0`_
support window: three years for Python and two years for core packages.
The NumPy upper bound is a separate project constraint.

We recommend installing in a virtual environment from ``uv``, ``conda`` or another source.

Further recommendations for selected HPC systems are given in the
:ref:`HPC platform guides<platform-index>`.

.. toctree::
    :hidden:

    advanced_installation_pip
    advanced_installation_uv
    advanced_installation_pixi
    advanced_installation_conda
    advanced_installation_spack

Globus Compute
--------------

`Globus Compute`_ may be installed optionally to submit simulation function
instances to remote Globus Compute endpoints::

    pip install globus-compute-sdk

This is an optional dependency; libEnsemble operates normally without it.
It is required when configuring ``SimSpecs.globus_compute_endpoint`` or
submitting with ``GlobusComputeExecutor``. Missing SDK support raises an
installation error; libEnsemble does not fall back to local execution.

See :ref:`Globus Compute - Remote User Functions<globus_compute_ref>` for
usage, and the :doc:`GlobusComputeExecutor API reference</executor/ex_globus_compute>`
for the full executor interface.

.. _Scientific Python SPEC 0: https://scientific-python.org/specs/spec-0000/
.. _Globus Compute: https://www.globus.org/compute
.. _Python: https://www.python.org/
.. _NumPy: https://numpy.org/
.. _psutil: https://pypi.org/project/psutil/
.. _pydantic: https://pydantic.dev/docs/validation/latest/get-started/
.. _gest-api: https://github.com/campa-consortium/gest-api
