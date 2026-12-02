|libE_logo|

|PyPI| |Conda| |Spack|

|Tests| |Coverage| |Docs| |Style| |JOSS|

.. after_badges_rst_tag

================================================================================
libEnsemble: Algorithmic ensembles of simulations for leadership-class computers
================================================================================

libEnsemble drives simulations with optimization, calibration, and UQ algorithms
on the world's leading supercomputers such as Frontier, Aurora, and Perlmutter.

• **Dynamically-sized simulations**: Generators can give each simulation its own MPI ranks and GPUs, even fractions of a GPU.
• **Automatic MPI and GPU launching**: libEnsemble builds compatible MPI runlines and GPU environment handling.
• **Portable**: The same script runs on laptops, clusters, Frontier, and Aurora.
• **Optimizer swapping**: Run Xopt, Optimas, and APOSMM generators through the `gest-api`_ standard.
• **Early stopping**: Cancel running simulations and immediately reuse their nodes and GPUs.
• **Nothing to deploy**: No databases, brokers, or servers. Runs inside a batch job or on a laptop.

`Quickstart`_

.. before_script_creator_tag

Try the |ScriptCreator| to generate customized scripts for running ensembles with your
MPI applications.

.. after_script_creator_tag

Installation
============

Install libEnsemble and its dependencies from PyPI_ using pip::

    pip install libensemble

Other install methods (conda-forge, Spack) are described in the docs_.

Basic Usage
===========

Define a problem with ``VOCS``, then pick a generator and simulator:

.. code-block:: python

    from gest_api.vocs import VOCS

    from libensemble import Ensemble
    from libensemble.gen_classes.sampling import UniformSample
    from libensemble.specs import GenSpecs, LibeSpecs, SimSpecs


    def six_hump_camel(calc_in: dict):
        x0, x1 = calc_in["x0"], calc_in["x1"]
        f = (4 - 2.1 * x0**2 + x0**4 / 3) * x0**2 + x0 * x1 + (-4 + 4 * x1**2) * x1**2
        return {"f": f}


    if __name__ == "__main__":
        vocs = VOCS(
            variables={"x0": [-3, 3], "x1": [-2, 2]},
            objectives={"f": "EXPLORE"},
        )

        ensemble = Ensemble(
            libE_specs=LibeSpecs(nworkers=4),
            sim_specs=SimSpecs(simulator=six_hump_camel, vocs=vocs),
            gen_specs=GenSpecs(generator=UniformSample(vocs), vocs=vocs, batch_size=50),
        )
        ensemble.run(sim_max=100)
        ensemble.save_output(__file__)

Swap in an Xopt, Optimas, or APOSMM generator to turn this into an optimization.

Simulations with Different Sizes on GPUs
========================================

The generator picks a resolution for each simulation and requests GPUs to match.
Coarse and fine runs share the allocation at the same time.

.. code-block:: python

    import numpy as np
    from gest_api import Generator
    from gest_api.vocs import VOCS

    from libensemble import Ensemble
    from libensemble.executors import MPIExecutor
    from libensemble.specs import GenSpecs, LibeSpecs, SimSpecs

    GPUS_FOR = {64: 0.5, 128: 1, 256: 4}  # resolution -> GPUs requested


    class MultiFidelitySampler(Generator):
        """Picks inputs *and* the resources to evaluate them with."""

        def __init__(self, vocs):
            self.vocs = vocs
            self.rng = np.random.default_rng(1)
            super().__init__(vocs)

        def _validate_vocs(self, vocs):
            pass

        def suggest(self, num_points):
            points = []
            for _ in range(num_points):
                res = int(self.rng.choice(list(GPUS_FOR)))
                points.append(
                    {
                        "x0": self.rng.uniform(-3, 3),
                        "x1": self.rng.uniform(-2, 2),
                        "resolution": res,
                        "num_gpus": GPUS_FOR[res],  # libEnsemble honors this per point
                    }
                )
            return points

        def ingest(self, results):
            pass  # an optimizer would update its model here


    def run_sim(input_dict, libE_info):
        # Ranks, nodes, and GPU assignment come from the generator's request
        task = libE_info["executor"].submit(
            app_name="my_sim",
            app_args=f"{input_dict['x0']} {input_dict['x1']} {input_dict['resolution']}",
            stdout="out.txt",
        )
        task.wait()
        return {"f": float(open("out.txt").readline())}


    if __name__ == "__main__":
        exctr = MPIExecutor()
        exctr.register_app(full_path="/path/to/my_sim.x", app_name="my_sim")

        vocs = VOCS(
            variables={"x0": [-3, 3], "x1": [-2, 2], "resolution": [64, 256]},
            objectives={"f": "MINIMIZE"},
        )

        ensemble = Ensemble(
            executor=exctr,
            libE_specs=LibeSpecs(
                nworkers=8,
                gpu_sharing_factor=2,  # allow two simulations per GPU
                sim_dirs_make=True,  # each simulation runs in its own directory
            ),
            sim_specs=SimSpecs(simulator=run_sim, vocs=vocs),
            gen_specs=GenSpecs(
                generator=MultiFidelitySampler(vocs),
                vocs=vocs,
                outputs=[("x0", float), ("x1", float), ("resolution", int), ("num_gpus", float)],
                batch_size=8,
            ),
        )
        ensemble.run(sim_max=64)

On a four-GPU node, a coarse run might launch with ``-np 1`` and
``CUDA_VISIBLE_DEVICES=1``, while a fine run gets ``-np 4`` and ``0,1,2,3``.
The same script scales across nodes in Slurm, PBS, LSF, or Flux allocations.

.. before_colab_tag

|Inline Example|

Try some other examples live in Colab.

+---------------------------------------------------------------+-------------------------------------+
| Description                                                   | Try online                          |
+===============================================================+=====================================+
| Simple Ensemble that makes a Sine wave.                       | |Simple Ensemble|                   |
+---------------------------------------------------------------+-------------------------------------+
| Ensemble with an MPI application.                             | |Ensemble with an MPI application|  |
+---------------------------------------------------------------+-------------------------------------+
| Optimization example that finds multiple minima.              | |Optimization example|              |
+---------------------------------------------------------------+-------------------------------------+
| Surrogate model generation with gpCAM.                        | |Surrogate Modeling|                |
+---------------------------------------------------------------+-------------------------------------+
| Bayesian Optimization with Xopt.                              | |Bayesian Optimization with Xopt|   |
+---------------------------------------------------------------+-------------------------------------+

.. after_colab_tag

There are many more examples in the `regression tests`_ and `Community Examples repository`_.

When to Use libEnsemble
=======================

libEnsemble fits best when:

- Simulations are **MPI or GPU applications** with varying resource needs.
- An **algorithm** chooses the next simulations from earlier results.
- Work runs **inside a batch allocation**, without extra services.

Parsl, Dask, and Ray excel at large numbers of Python tasks. libEnsemble focuses on
the loop around MPI simulations: choosing inputs, sizing resources, launching, and
stopping runs, with all results recorded in one restartable history array.

Used for accelerator design (OPAL_, WarpX_), Bayesian calibration (Surmise_), and
multi-minima optimization (APOSMM_).

Resources
=========

**Support:**

- Ask questions or report issues on GitHub_.
- Email ``libEnsemble@lists.mcs.anl.gov`` to request `libEnsemble Slack page`_.

**Further Information:**

- Documentation is provided by ReadtheDocs_.
- Contributions_ to libEnsemble are welcome.
- Browse production functions and workflows in the `Community Examples repository`_.

**Cite libEnsemble:**

.. code-block:: bibtex

  @article{Hudson2022,
    title   = {{libEnsemble}: A Library to Coordinate the Concurrent
               Evaluation of Dynamic Ensembles of Calculations},
    author  = {Stephen Hudson and Jeffrey Larson and John-Luke Navarro and Stefan M. Wild},
    journal = {{IEEE} Transactions on Parallel and Distributed Systems},
    volume  = {33},
    number  = {4},
    pages   = {977--988},
    year    = {2022},
    doi     = {10.1109/tpds.2021.3082815}
  }

.. |libE_logo| image:: https://raw.githubusercontent.com/Libensemble/libensemble/main/docs/images/libE_logo.png
   :align: middle
   :alt: libEnsemble
.. |PyPI| image:: https://img.shields.io/pypi/v/libensemble.svg?color=blue
   :target: https://pypi.org/project/libensemble
.. |Conda| image:: https://img.shields.io/conda/v/conda-forge/libensemble
   :target: https://anaconda.org/conda-forge/libensemble
.. |Spack| image:: https://img.shields.io/spack/v/py-libensemble?color=blue
   :target: https://packages.spack.io/package.html?name=py-libensemble
.. |Tests| image:: https://github.com/Libensemble/libensemble/actions/workflows/extra.yml/badge.svg?branch=main
   :target: https://github.com/Libensemble/libensemble/actions
.. |Coverage| image:: https://app.codecov.io/github/Libensemble/libensemble/graph/badge.svg
   :target: https://app.codecov.io/github/Libensemble/libensemble
.. |Docs| image:: https://readthedocs.org/projects/libensemble/badge/?maxAge=2592000
   :target: https://libensemble.readthedocs.org/en/latest/
   :alt: Documentation Status
.. |Style| image:: https://img.shields.io/badge/code%20style-black-000000.svg
   :target: https://github.com/psf/black
   :alt: Code style: black
.. |JOSS| image:: https://joss.theoj.org/papers/10.21105/joss.06031/status.svg
   :target: https://doi.org/10.21105/joss.06031
   :alt: JOSS Status

.. _APOSMM: https://link.springer.com/article/10.1007/s12532-017-0131-4
.. _Community Examples repository: https://github.com/Libensemble/libe-community-examples
.. _conda-forge: https://conda-forge.org/
.. _Contributions: https://github.com/Libensemble/libensemble/blob/main/CONTRIBUTING.rst
.. _docs: https://libensemble.readthedocs.io/en/main/advanced_installation.html
.. _gest-api: https://gest-api.readthedocs.io/en/latest/
.. _GitHub: https://github.com/Libensemble/libensemble
.. _libEnsemble Slack page: https://libensemble.slack.com
.. _OPAL: http://amas.web.psi.ch/docs/opal/opal_user_guide-1.6.0.pdf
.. _PyPI: https://pypi.org
.. _Quickstart: https://libensemble.readthedocs.io/en/main/introduction.html
.. _ReadtheDocs: https://libensemble.readthedocs.io/en/latest/
.. _regression tests: https://github.com/Libensemble/libensemble/tree/main/libensemble/tests/regression_tests
.. _Surmise: https://surmise.readthedocs.io/en/latest/index.html
.. _WarpX: https://warpx.readthedocs.io/en/latest/

.. |Inline Example| image:: https://colab.research.google.com/assets/colab-badge.svg
  :target:  https://colab.research.google.com/github/Libensemble/libensemble/blob/develop/examples/readme_notebook.ipynb

.. |Simple Ensemble| image:: https://colab.research.google.com/assets/colab-badge.svg
  :target:  https://colab.research.google.com/github/Libensemble/libensemble/blob/develop/examples/tutorials/simple_sine/sine_tutorial_notebook.ipynb

.. |Ensemble with an MPI application| image:: https://colab.research.google.com/assets/colab-badge.svg
  :target:  https://colab.research.google.com/github/Libensemble/libensemble/blob/develop/examples/tutorials/forces_with_executor/forces_tutorial_notebook.ipynb

.. |Optimization example| image:: https://colab.research.google.com/assets/colab-badge.svg
  :target:  https://colab.research.google.com/github/Libensemble/libensemble/blob/develop/examples/tutorials/aposmm/aposmm_tutorial_notebook.ipynb

.. |Surrogate Modeling| image:: https://colab.research.google.com/assets/colab-badge.svg
  :target:  https://colab.research.google.com/github/Libensemble/libensemble/blob/develop/examples/tutorials/gpcam_surrogate_model/gpcam.ipynb

.. |Bayesian Optimization with Xopt| image:: https://colab.research.google.com/assets/colab-badge.svg
  :target:  https://colab.research.google.com/github/Libensemble/libensemble/blob/develop/examples/tutorials/xopt_bayesian_gen/xopt_EI_example.ipynb

.. |ScriptCreator| image:: https://img.shields.io/badge/Script_Creator-purple
   :target: https://libensemble.github.io/script-creator/
   :alt: Script Creator
