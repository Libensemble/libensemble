.. _globus_compute_ref:

======================================
Globus Compute - Remote User Functions
======================================

`Globus Compute`_ runs Python callables on remote resources. libEnsemble can
submit simulation work directly from the manager or let a local simulator
submit individual calls through a ``GlobusComputeExecutor``.

Both approaches require an authenticated `Globus`_ client, an active
`Globus Compute endpoint`_, and the SDK on the machine running libEnsemble::

    pip install globus-compute-sdk

There is no local fallback if the SDK is missing. The endpoint must have a
compatible Python environment and all libraries, applications, and input data
needed by the callable. Callables, arguments, and results must be serializable
by Globus Compute and are subject to its `service limits`_. A remote callable
cannot use the libEnsemble manager communicator.

.. _gc_only_mode:

Manager-side submission (GC-only mode)
---------------------------------------

Set ``SimSpecs.globus_compute_endpoint`` to your endpoint ID and run the script
with Python, not an MPI launcher. Simulations run remotely without local
simulation workers. The generator stays local, even if ``gen_on_worker`` is set.
The endpoint needs libEnsemble and the dependencies your simulation uses,
including ``gest-api`` for a gest-api simulator. Use a non-persistent
``simulator`` or legacy ``sim_f``. Local resource management, simulation-directory
staging, and ``cache_long_sims`` are not available in this mode.

Use ``LibeSpecs.nworkers`` to limit how many remote tasks can be outstanding
at once (default: one; ``0`` or ``None`` also means one). The endpoint decides
how many run in parallel. If your allocator groups several rows into one
simulation call, the batch counts as one remote task. A legacy ``sim_f`` receives
the whole batch; a gest-api ``simulator`` still receives one point at a time.
An exception in a batch means no partial results are returned.

This script samples a scalar and evaluates it remotely. Set
``LIBE_GLOBUS_COMPUTE_ENDPOINT`` to your endpoint ID before running it.

.. code-block:: python

    import os

    from gest_api.vocs import VOCS

    from libensemble import Ensemble
    from libensemble.gen_classes.external.sampling import UniformSample
    from libensemble.specs import GenSpecs, LibeSpecs, SimSpecs


    def square(point):
        return {"f": float(point["x"] ** 2)}


    if __name__ == "__main__":
        vocs = VOCS(variables={"x": [-3.0, 3.0]}, objectives={"f": "MINIMIZE"})
        ensemble = Ensemble(
            sim_specs=SimSpecs(
                simulator=square,
                vocs=vocs,
                globus_compute_endpoint=os.environ["LIBE_GLOBUS_COMPUTE_ENDPOINT"],
            ),
            gen_specs=GenSpecs(
                generator=UniformSample(vocs),
                vocs=vocs,
                persis_in=["sim_id", "f", "sim_status"],
                batch_size=4,
            ),
            libE_specs=LibeSpecs(nworkers=4),
        )
        H, _, flag = ensemble.run(sim_max=20, wallclock_max=300)
        if flag:
            raise SystemExit(f"Ensemble finished with flag {flag}")
        print(H["f"].min())

Results, timeouts, and cancellation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Check the run flag: ``0`` means normal completion, ``1`` means a submission or
evaluation failed, and ``2`` means a timeout (which takes precedence). Errors
are logged. Failed rows count toward ``sim_max`` but do not satisfy ``stop_val``.
They are marked ended without writing outputs, so check ``H["sim_status"]``
before using results. Include ``sim_status`` in ``GenSpecs.persis_in`` if the
generator also needs to check the status.

After stopping new submissions, the manager waits up to ``worker_timeout``
seconds for outstanding results (default: one second; ``None`` removes this
additional limit). ``wallclock_max`` can cut that wait short. If
``final_gen_send=True``, any remaining completed results are then sent to the
generator. These limits apply to waiting for remote results, not to
authentication, generator cleanup, or Python process exit.

Cancellation is best effort and does not guarantee that remote work stops.
With ``kill_canceled_sims=True``, set ``cancel_requested`` on every row in a
batch to request cancellation of that batch. The manager also tries to cancel
outstanding work when it stops waiting. History records the outcome using
constants from ``libensemble.message_numbers``:

* ``TASK_FAILED``: the submission or evaluation failed.
* ``MAN_SIGNAL_KILL``: cancellation was confirmed locally; the rows are marked ended.
* ``WORKER_KILL_ON_TIMEOUT``: the manager stopped waiting without a result or
  confirmed cancellation; the rows remain unfinished.

Launching an MPI application on the endpoint
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A remote simulator can launch an MPI application only if the endpoint's job
allocation, execution environment, and site policy support it. Configure an
appropriate MPI runtime and launcher, obtain the required ranks, and make sure
the executable and its data are available on the endpoint filesystem. Local
libEnsemble resources are not passed to the endpoint. For example, a remote
simulator on an endpoint with MPICH and four allocated ranks could do this::

    def mpi_simulator(point):
        from libensemble.executors import MPIExecutor

        executor = MPIExecutor(custom_info={"mpi_runner": "mpich"})
        executor.register_app(full_path="/home/user/forces.x", app_name="forces")
        task = executor.submit(app_name="forces", num_procs=4)
        task.wait()
        if not task.success:
            raise RuntimeError(f"forces finished with task state {task.state}")
        return {"f": float(task.read_stdout().strip())}

This example assumes the application prints only the objective value to stdout.

.. _gc_executor_approach:

Submission from a local simulator
---------------------------------

Use a :class:`GlobusComputeExecutor<libensemble.executors.globus_compute_executor.GlobusComputeExecutor>`
when the simulator runs on a regular libEnsemble worker and offloads part of its
work. Pass the executor explicitly as ``Ensemble(executor=executor)`` and leave
``SimSpecs.globus_compute_endpoint`` unset. The local simulator can poll the
manager for a stop signal; the remote callable cannot.

Set ``LIBE_GLOBUS_COMPUTE_ENDPOINT`` before running this script. ``app_args`` is
a sequence of positional arguments: ``(vector,)`` passes the vector as one
argument. With no arguments, omit ``app_args`` or pass ``()``.

.. code-block:: python

    import logging
    import os
    import time
    from concurrent.futures import CancelledError

    import numpy as np
    from gest_api.vocs import VOCS

    from libensemble import Ensemble
    from libensemble.executors import GlobusComputeExecutor
    from libensemble.gen_classes.external.sampling import UniformSample
    from libensemble.message_numbers import TASK_FAILED, WORKER_DONE, WORKER_KILL
    from libensemble.specs import GenSpecs, LibeSpecs, SimSpecs


    def squared_norm(vector):
        return float(sum(value * value for value in vector))


    def local_sim(H, persis_info, sim_specs, libE_info):
        executor = libE_info["executor"]
        out = np.zeros(1, dtype=sim_specs["out"])
        out["f"] = np.nan
        vector = (float(H["x"][0]), float(H["y"][0]))
        try:
            task = executor.submit(func=squared_norm, app_args=(vector,))
            while not task.done():
                if executor.manager_kill_received():
                    task.kill()
                    if not task.cancelled():
                        logging.warning("Stopped waiting; remote work may still finish")
                    return out, persis_info, WORKER_KILL
                time.sleep(0.1)
            out["f"] = task.result()
        except CancelledError:
            return out, persis_info, WORKER_KILL
        except Exception:
            logging.exception("Globus Compute submission or evaluation failed")
            return out, persis_info, TASK_FAILED
        return out, persis_info, WORKER_DONE


    if __name__ == "__main__":
        vocs = VOCS(
            variables={"x": [-3.0, 3.0], "y": [-3.0, 3.0]},
            objectives={"f": "MINIMIZE"},
        )
        ensemble = Ensemble(
            executor=GlobusComputeExecutor(os.environ["LIBE_GLOBUS_COMPUTE_ENDPOINT"]),
            sim_specs=SimSpecs(sim_f=local_sim, vocs=vocs),
            gen_specs=GenSpecs(generator=UniformSample(vocs), vocs=vocs, persis_in=["sim_id", "f"], batch_size=2),
            libE_specs=LibeSpecs(comms="local", nworkers=2, disable_resource_manager=True),
        )
        H, _, flag = ensemble.run(sim_max=4, wallclock_max=300)
        values = H["f"][H["sim_ended"] & np.isfinite(H["f"])]
        if flag or not len(values):
            raise SystemExit(f"No usable ensemble result (flag {flag})")
        print(values.min())

Use ``task.result()`` for the return value or to raise a task error. Use
``task.wait()`` if you only need the final task state. ``task.kill()`` attempts
cancellation but does not stop work already accepted by Globus Compute. See
the :doc:`GlobusComputeExecutor API reference<../executor/ex_globus_compute>`
for argument, result, and timeout details.

.. _Globus Compute: https://www.globus.org/compute
.. _Globus Compute endpoint: https://globus-compute.readthedocs.io/en/latest/endpoints/endpoints.html
.. _Globus: https://www.globus.org/
.. _service limits: https://globus-compute.readthedocs.io/en/latest/limits.html
