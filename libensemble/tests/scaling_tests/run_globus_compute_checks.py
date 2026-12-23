"""Run live Globus Compute checks with an explicitly supplied endpoint UUID."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import numpy as np
from gest_api.vocs import VOCS
from globus_compute_sdk.errors import TaskExecutionFailed

from libensemble import Ensemble
from libensemble.executors import GlobusComputeExecutor
from libensemble.gen_classes.preloaded import PreloadedSampleGenerator
from libensemble.message_numbers import (
    CACHE_RETRIEVE,
    MAN_SIGNAL_KILL,
    TASK_FAILED,
    WORKER_DONE,
    WORKER_KILL_ON_TIMEOUT,
)
from libensemble.specs import GenSpecs, LibeSpecs, SimSpecs


def remote_probe(*values):
    from uuid import uuid4

    if any(value < 0 for value in values):
        raise ValueError("intentional Globus Compute probe failure")
    return sum(value**2 for value in values), uuid4().hex


def remote_vector_probe(vector):
    return sum(value**2 for value in vector)


def remote_sim(point, libE_info, delay=0):
    from time import sleep
    from uuid import uuid4

    if libE_info["comm"] is not None:
        raise RuntimeError("Unexpected manager communicator on the endpoint")
    if delay:
        sleep(delay)
    value = float(point["x"])
    if value < 0:
        raise ValueError("intentional Globus Compute probe failure")
    return {"f": value**2, "probe": uuid4().hex}


class RecordingGenerator(PreloadedSampleGenerator):
    def __init__(self, points, vocs):
        super().__init__(points, vocs=vocs, batch_size=len(points))
        self.feedback = []

    def ingest(self, rows):
        self.feedback.extend(rows)


def manager_run(endpoint, timeout, points, *, cache_dir=None, delay=0, nworkers=2):
    vocs = VOCS(variables={"x": [-10.0, 10.0]}, objectives={"f": "MINIMIZE"}, observables=["probe"])
    points = [{"x": value, "priority": priority} for value, priority in points]
    generator = RecordingGenerator(points, vocs)
    ensemble = Ensemble(
        sim_specs=SimSpecs(
            simulator=remote_sim,
            vocs=vocs,
            outputs=[("f", float), ("probe", "U32")],
            user={"delay": delay},
            globus_compute_endpoint=endpoint,
        ),
        gen_specs=GenSpecs(
            generator=generator,
            vocs=vocs,
            outputs=[("x", float), ("priority", int)],
            persis_in=["sim_id", "f", "sim_status"],
            batch_evaluate_same_priority=True,
        ),
        libE_specs=LibeSpecs(
            comms="local",
            nworkers=nworkers,
            safe_mode=True,
            final_gen_send=True,
            disable_log_files=True,
            cache_long_sims=cache_dir is not None,
            cache_min_runtime=0,
            cache_dir=cache_dir,
        ),
    )
    history, _, flag = ensemble.run(sim_max=len(points), wallclock_max=timeout)
    return history, flag, generator.feedback


def check_manager(endpoint, timeout, cache_dir):
    points = [(2.0, 3), (3.0, 3), (2.0, 2), (4.0, 2), (2.0, 1), (3.0, 1)]
    first, flag, feedback = manager_run(endpoint, timeout, points, cache_dir=cache_dir, nworkers=0)
    assert flag == 0 and first["sim_ended"].all(), (flag, first)
    assert list(first["sim_status"]) == [WORKER_DONE] * 4 + [CACHE_RETRIEVE] * 2, first
    np.testing.assert_array_equal(first["f"], [4, 9, 4, 16, 4, 9])
    assert set(first["sim_worker"]) == {1} and not first["gen_worker"].any(), first
    assert first["probe"][0] != first["probe"][2], "A mixed-hit batch must recompute its hit row too"
    assert first["probe"][4] in first["probe"][[0, 2]] and first["probe"][5] == first["probe"][1], first
    assert {row["sim_id"] for row in feedback} == set(range(len(points))), feedback

    second, flag, _ = manager_run(endpoint, timeout, points, cache_dir=cache_dir, nworkers=0)
    assert flag == 0 and second["sim_ended"].all(), (flag, second)
    assert all(second["sim_status"] == CACHE_RETRIEVE), second
    np.testing.assert_array_equal(second["f"], first["f"])
    print("PASS: remote serialization, feedback, default worker count, full/mixed hits, and disk cache reuse")

    points = [(2.0, 2), (-1.0, 2), (3.0, 1), (4.0, 1)]
    history, flag, feedback = manager_run(endpoint, timeout, points)
    assert flag == 1 and history["sim_ended"].all(), (flag, history)
    assert list(history["sim_status"]) == [TASK_FAILED, TASK_FAILED, WORKER_DONE, WORKER_DONE], history
    np.testing.assert_array_equal(history["f"][2:], [9, 16])
    assert set(history["sim_worker"]) == {1, 2}, history
    assert {row["sim_id"] for row in feedback} == set(range(len(points))), feedback
    print("PASS: two virtual workers and a controlled remote batch failure")


def check_executor(endpoint, timeout):
    executor = GlobusComputeExecutor(endpoint)
    empty = executor.submit(func=remote_probe)
    assert empty.result(timeout=timeout)[0] == 0
    vector = executor.submit(func=remote_vector_probe, app_args=((3, 4),))
    assert vector.result(timeout=timeout) == 25

    many = executor.submit(func=remote_probe, app_args=(3, 4))
    many.wait(timeout=timeout)
    assert many.success and many.result()[0] == 25
    many.kill()
    assert many.state == "FINISHED" and not many.cancelled()

    failing = executor.submit(func=remote_probe, app_args=(-1,))
    failing.wait(timeout=timeout)
    assert failing.state == "FAILED"
    try:
        failing.result()
    except TaskExecutionFailed as error:
        assert "intentional Globus Compute probe failure" in str(error), error
    else:
        raise AssertionError("Expected the remote exception from result()")

    def local_sim(point, libE_info):
        local_executor = libE_info["executor"]
        local_executor.manager_poll()
        task = local_executor.submit(func=remote_probe, app_args=(float(point["x"]),))
        return {"f": task.result(timeout=timeout)[0]}

    vocs = VOCS(variables={"x": [0.0, 10.0]}, objectives={"f": "MINIMIZE"})
    ensemble = Ensemble(
        executor=executor,
        sim_specs=SimSpecs(simulator=local_sim, vocs=vocs),
        gen_specs=GenSpecs(generator=PreloadedSampleGenerator([{"x": 5.0}], vocs=vocs, batch_size=1), vocs=vocs),
        libE_specs=LibeSpecs(comms="threads", nworkers=1, disable_resource_manager=True, disable_log_files=True),
    )
    history, _, flag = ensemble.run(sim_max=1, wallclock_max=timeout)
    assert flag == 0 and history["sim_ended"].all() and history["f"][0] == 25, (flag, history)
    print("PASS: executor arguments, results, exceptions, completed-task cancellation, and worker propagation")


def check_timeout(endpoint, timeout):
    history, flag, _ = manager_run(endpoint, timeout, [(2.0, 1)], delay=2 * timeout, nworkers=1)
    assert flag == 2 and len(history) == 1 and history["sim_started"][0], (flag, history)
    assert history["kill_sent"][0], history
    expected_status = MAN_SIGNAL_KILL if history["sim_ended"][0] else WORKER_KILL_ON_TIMEOUT
    assert history["sim_status"][0] == expected_status, history
    print("PASS: manager stops waiting on timeout; the SDK or endpoint may still finish the task")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=os.environ.get("LIBE_GLOBUS_COMPUTE_ENDPOINT"), help="Endpoint UUID")
    parser.add_argument("--timeout", type=int, default=180, help="Seconds allowed per normal check (default: 180)")
    parser.add_argument("--check-timeout", action="store_true", help="Also submit a slow task and test manager timeout")
    args = parser.parse_args()
    try:
        endpoint = str(UUID(args.endpoint or ""))
    except ValueError:
        parser.error("provide an endpoint UUID with --endpoint or LIBE_GLOBUS_COMPUTE_ENDPOINT")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    with TemporaryDirectory(prefix="libe-globus-check-") as cache_dir:
        check_manager(endpoint, args.timeout, Path(cache_dir))
        check_executor(endpoint, args.timeout)
        if args.check_timeout:
            check_timeout(endpoint, min(args.timeout, 15))


if __name__ == "__main__":
    main()
