"""Exercise manager-side Globus Compute without credentials or local workers."""

# Do not change these lines - they are parsed by run-tests.sh
# TESTSUITE_COMMS: local
# TESTSUITE_NPROCS: 1

import os
import sys
import threading
from concurrent.futures import Future
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from gest_api.vocs import VOCS

from libensemble import Ensemble
from libensemble.alloc_funcs.start_only_persistent import only_persistent_gens
from libensemble.executors import GlobusComputeExecutor
from libensemble.gen_classes.external.sampling import UniformSample
from libensemble.gen_classes.preloaded import PreloadedSampleGenerator
from libensemble.libE import libE
from libensemble.message_numbers import (
    CACHE_RETRIEVE,
    MAN_SIGNAL_KILL,
    TASK_FAILED,
    WORKER_DONE,
    WORKER_KILL_ON_TIMEOUT,
)
from libensemble.specs import AllocSpecs, GenSpecs, LibeSpecs, SimSpecs
from libensemble.utils.globus_compute import GCSession

ENDPOINT = "mock-endpoint"


def legacy_sim(H, persis_info, sim_specs, libE_info):
    assert libE_info["comm"] is None and "executor" not in libE_info
    assert libE_info["workerID"] > 0
    assert len(H) == len(libE_info["H_rows"])
    out = np.zeros(len(H), dtype=sim_specs["out"])
    out["f"] = H["x"] ** 2
    return out, {"batch_size": len(H)}


def square(point, libE_info):
    assert libE_info["comm"] is None and "executor" not in libE_info
    return {"f": point["x"] ** 2}


def failing_gest_sim(point):
    raise ValueError("deliberate gest-api simulator error")


class FeedbackSampler(UniformSample):
    def __init__(self, vocs):
        super().__init__(vocs)
        self.feedback = []

    def suggest(self, n_trials):
        assert threading.current_thread() is not threading.main_thread()
        return super().suggest(n_trials)

    def ingest(self, trials):
        self.feedback.extend(trials)


class FakeExecutor:
    def __init__(self, *, fill=1, run=True, serializer=None):
        self.fill = fill
        self.run = run
        self.serializer = serializer
        self.funcs = []
        self.pending = []
        self.futures = []
        self.rows = []
        self.peak = 0

    def _roundtrip(self, value):
        return self.serializer.deserialize(self.serializer.serialize(value)) if self.serializer else value

    def register_function(self, func):
        self.funcs.append(self._roundtrip(func))
        return len(self.funcs) - 1

    def submit_to_registered_function(self, fid, args):
        f = Future()
        self.futures.append(f)
        self.rows.append(args[3]["H_rows"].tolist())
        self.pending.append((f, fid, args))
        self.peak = max(self.peak, sum(not future.done() for future in self.futures))
        if self.run and len(self.pending) >= self.fill:
            for future, function_id, parameters in self.pending:
                try:
                    result = self.funcs[function_id](*self._roundtrip(parameters))
                    future.set_result(self._roundtrip(result))
                except Exception as exc:
                    future.set_exception(exc)
            self.pending.clear()
        return f


def make_specs(*, gest=False, batch_size=4):
    vocs = VOCS(variables={"x": [-3.0, 3.0]}, objectives={"f": "MINIMIZE"})
    if gest:
        sim_specs = SimSpecs(simulator=square, vocs=vocs, globus_compute_endpoint=ENDPOINT)
    else:
        sim_specs = SimSpecs(sim_f=legacy_sim, vocs=vocs, globus_compute_endpoint=ENDPOINT)
    sampler = FeedbackSampler(vocs)
    gen_specs = GenSpecs(
        generator=sampler,
        vocs=vocs,
        outputs=[("x", float), ("priority", float)],
        persis_in=["sim_id", "f", "sim_status"],
        batch_size=batch_size,
    )
    return sim_specs, gen_specs, sampler


def batch_alloc(alloc_f=only_persistent_gens):
    return AllocSpecs(alloc_f=alloc_f, user={"batch_evaluate_same_priority": True})


def setup_sdk(sdk, executor):
    GCSession.clear()
    sdk.setitem(sys.modules, "globus_compute_sdk", SimpleNamespace(Executor=lambda endpoint_id: executor))
    sdk.setattr("libensemble.libE.start_proc_team", mock.Mock(side_effect=AssertionError("launched local workers")))
    sdk.setattr("libensemble.ensemble.mpi_init", mock.Mock(side_effect=AssertionError("initialized MPI")))
    sdk.setattr(
        sys.modules["libensemble.tools.parse_args"],
        "mpi_init",
        mock.Mock(side_effect=AssertionError("initialized MPI")),
    )


@pytest.mark.parametrize("count,comms,parse_args", [(0, "local", False), (2, "mpi", False), (0, "mpi", True)])
def test_virtual_worker_concurrency(monkeypatch, count, comms, parse_args):
    executor = FakeExecutor(fill=count or 1)
    setup_sdk(monkeypatch, executor)
    monkeypatch.setattr(sys, "argv", ["test_gc_manager_submit.py"])
    sim_specs, gen_specs, sampler = make_specs()
    libE_specs = LibeSpecs(comms=comms, nworkers=count, gen_on_worker=True, disable_log_files=True)
    ensemble = Ensemble(sim_specs=sim_specs, gen_specs=gen_specs, libE_specs=libE_specs, parse_args=parse_args)
    assert ensemble.is_manager and ensemble.nworkers == (count or 1)
    H, _, flag = ensemble.run(sim_max=8)
    assert flag == 0 and H["sim_ended"].sum() == 8
    assert executor.peak == (count or 1)
    assert set(H["sim_worker"]) == set(range(1, (count or 1) + 1))
    assert not H["gen_worker"].any()
    assert len(sampler.feedback) == 4
    assert all(trial["sim_status"] == WORKER_DONE for trial in sampler.feedback)
    np.testing.assert_allclose(H["f"], H["x"] ** 2)


@pytest.mark.parametrize("gest", [False, True])
def test_batches_keep_rows_and_feedback(monkeypatch, gest):
    check_batches(monkeypatch, gest)


def check_batches(monkeypatch, gest, serializer=None):
    executor = FakeExecutor(serializer=serializer)
    setup_sdk(monkeypatch, executor)
    sim_specs, gen_specs, sampler = make_specs(gest=gest, batch_size=3)
    if serializer is not None:
        exponent = 2

        def serialized_sim(point):
            return {"f": point["x"] ** exponent}

        sim_specs.simulator = serialized_sim
    specs = LibeSpecs(nworkers=1, disable_log_files=True)
    alloc = batch_alloc()
    H, persis_info, flag = libE(sim_specs, gen_specs, {"sim_max": 5}, alloc_specs=alloc, libE_specs=specs)
    assert executor.rows == [[0, 1, 2], [3, 4]] and executor.peak == 1
    assert flag == 0 and H["sim_ended"].sum() == 5
    np.testing.assert_allclose(H["f"][:5], H["x"][:5] ** 2)
    assert len(sampler.feedback) == 3
    if not gest:
        assert persis_info[1]["batch_size"] == 2


def test_sdk_serialization(monkeypatch):
    serialize = pytest.importorskip("globus_compute_sdk.serialize")
    check_batches(monkeypatch, gest=True, serializer=serialize.ComputeSerializer())


def test_missing_sdk(monkeypatch):
    setup_sdk(monkeypatch, None)
    monkeypatch.setitem(sys.modules, "globus_compute_sdk", None)
    sim_specs, gen_specs, _ = make_specs()
    with pytest.raises(ModuleNotFoundError, match="pip install globus-compute-sdk"):
        libE(sim_specs, gen_specs, {"sim_max": 1})


def test_submission_error_and_gest_simulator_error(monkeypatch):
    executor = FakeExecutor()
    setup_sdk(monkeypatch, executor)
    sim_specs, gen_specs, _ = make_specs(gest=True)
    sim_specs.simulator = failing_gest_sim
    submit = executor.submit_to_registered_function

    def reject_first(*args, **kwargs):
        if executor.submit_to_registered_function.call_count == 1:
            raise RuntimeError("submission rejected")
        return submit(*args, **kwargs)

    executor.submit_to_registered_function = mock.Mock(side_effect=reject_first)
    H, _, flag = libE(sim_specs, gen_specs, {"sim_max": 2}, libE_specs=LibeSpecs(disable_log_files=True))
    assert flag == 1 and H["sim_ended"][:2].all()
    assert list(H["sim_status"][:2]) == [TASK_FAILED, TASK_FAILED]
    assert executor.submit_to_registered_function.call_count == 2
    assert "deliberate gest-api simulator error" in str(executor.futures[0].exception())


@pytest.mark.parametrize("batch", [False, True])
def test_cache_saved_and_reused(monkeypatch, tmp_path, batch):
    executor = FakeExecutor()
    setup_sdk(monkeypatch, executor)

    def run(threshold):
        sim_specs, gen_specs, sampler = make_specs(batch_size=2)
        alloc = batch_alloc() if batch else AllocSpecs()
        libe = LibeSpecs(
            disable_log_files=True,
            cache_long_sims=True,
            cache_dir=tmp_path,
            cache_min_runtime=threshold,
            final_gen_send=True,
        )
        H, _, flag = libE(sim_specs, gen_specs, {"sim_max": 2}, alloc_specs=alloc, libE_specs=libe)
        assert flag == 0 and len(sampler.feedback) == 2 and H["sim_ended"].all()
        return H

    fast = run(100)
    assert all(fast["sim_status"] == WORKER_DONE)
    assert len(executor.rows) == (1 if batch else 2)
    assert not list(tmp_path.glob("*.meta.json"))

    first = run(0)
    assert all(first["sim_status"] == WORKER_DONE)
    assert len(executor.rows) == (2 if batch else 4)
    assert len(list(tmp_path.glob("*.meta.json"))) == 1

    cached = run(100)
    assert len(executor.rows) == (2 if batch else 4)
    assert all(cached["sim_status"] == CACHE_RETRIEVE)
    np.testing.assert_array_equal(first["f"], cached["f"])

    if batch:
        (cache_file,) = tmp_path.glob("*.npy")
        entries = np.load(cache_file, allow_pickle=True)
        assert len(entries) == 2 and "sim_status" not in entries.dtype.names
        np.save(cache_file, entries[:1])
        rerun = run(100)
        assert executor.rows == [[0, 1], [0, 1], [0, 1]]
        assert all(rerun["sim_status"] == WORKER_DONE)
        np.testing.assert_array_equal(first["f"], rerun["f"])


@pytest.mark.parametrize("final_drain", [False, True])
def test_failure_status(monkeypatch, tmp_path, final_drain):
    executor = FakeExecutor(run=False)
    setup_sdk(monkeypatch, executor)
    sim_specs, gen_specs, sampler = make_specs(batch_size=2)

    def alloc(W, H, ss, gs, als, persis_info, info):
        if executor.futures and not executor.futures[-1].done():
            executor.futures[-1].set_exception(RuntimeError("deliberate remote failure"))
            if final_drain:
                return {}, persis_info, 1
        return only_persistent_gens(W, H, ss, gs, als, persis_info, info)

    H, _, flag = libE(
        sim_specs,
        gen_specs,
        {"sim_max": 4, "stop_val": ("f", 0.01)},
        alloc_specs=batch_alloc(alloc),
        libE_specs=LibeSpecs(
            nworkers=1,
            disable_log_files=True,
            final_gen_send=True,
            cache_long_sims=True,
            cache_dir=tmp_path,
            cache_min_runtime=0,
        ),
    )
    assert flag == 1
    assert not list(tmp_path.glob("*.meta.json"))
    assert H["sim_ended"].sum() == (2 if final_drain else 4)
    assert all(H["sim_status"][H["sim_ended"]] == TASK_FAILED)
    assert len(sampler.feedback) == H["sim_ended"].sum()


@pytest.mark.parametrize("cancel_succeeds", [False, True])
def test_requested_cancellation_preserves_batch_slot(monkeypatch, cancel_succeeds):
    executor = FakeExecutor(run=False)
    setup_sdk(monkeypatch, executor)
    sim_specs, gen_specs, _ = make_specs(batch_size=2)

    def alloc(W, H, ss, gs, als, persis_info, info):
        if executor.futures and not H["sim_ended"].all():
            future = executor.futures[0]
            if not cancel_succeeds:
                future.task_id = "acknowledged"
            if H["kill_sent"].all():
                assert not cancel_succeeds and W[1]["active"]
                result = np.zeros(2, dtype=ss["out"])
                future.set_result(result)
            elif not H["cancel_requested"][0]:
                H["cancel_requested"][0] = True
            else:
                assert not H["kill_sent"].any()
                H["cancel_requested"] = True
        return only_persistent_gens(W, H, ss, gs, als, persis_info, info)

    H, _, flag = libE(
        sim_specs,
        gen_specs,
        {"sim_max": 2},
        alloc_specs=batch_alloc(alloc),
        libE_specs=LibeSpecs(kill_canceled_sims=True, disable_log_files=True),
    )
    assert flag == 0 and H["sim_ended"].all() and H["kill_sent"].all()
    assert np.all(H["sim_status"] == (MAN_SIGNAL_KILL if cancel_succeeds else WORKER_DONE))
    assert executor.futures[0].cancelled() == cancel_succeeds


@pytest.mark.parametrize("running", [False, True])
@pytest.mark.parametrize("wallclock", [False, True])
def test_shutdown_cancellation(monkeypatch, tmp_path, running, wallclock):
    executor = FakeExecutor(run=False)
    setup_sdk(monkeypatch, executor)
    sim_specs, gen_specs, _ = make_specs(batch_size=2)

    def alloc(W, H, ss, gs, als, persis_info, info):
        if executor.futures:
            future = executor.futures[0]
            if running and not future.running():
                future.set_running_or_notify_cancel()
            if not wallclock:
                return {}, persis_info, 1
        return only_persistent_gens(W, H, ss, gs, als, persis_info, info)

    H, _, flag = libE(
        sim_specs,
        gen_specs,
        {"wallclock_max": 0.2} if wallclock else {"sim_max": 2},
        alloc_specs=batch_alloc(alloc),
        libE_specs=LibeSpecs(
            nworkers=1,
            disable_log_files=True,
            worker_timeout=None if wallclock else 0,
            cache_long_sims=True,
            cache_dir=tmp_path,
            cache_min_runtime=0,
        ),
    )
    assert flag == 2 and executor.peak == 1
    assert not list(tmp_path.glob("*.meta.json"))
    assert np.all(H["kill_sent"]) and np.all(H["sim_started"])
    assert np.all(H["sim_ended"] == (not running))
    assert np.all(H["sim_status"] == (WORKER_KILL_ON_TIMEOUT if running else MAN_SIGNAL_KILL))
    assert executor.futures[0].cancelled() == (not running)


@pytest.mark.skipif(not os.environ.get("LIBE_GLOBUS_COMPUTE_ENDPOINT"), reason="requires an opt-in endpoint")
def test_real_endpoint(tmp_path, monkeypatch):
    pytest.importorskip("globus_compute_sdk")
    from globus_compute_sdk.errors import TaskExecutionFailed

    monkeypatch.chdir(tmp_path)
    endpoint = os.environ["LIBE_GLOBUS_COMPUTE_ENDPOINT"]
    GCSession.clear()

    def evaluate(x):
        if x < 0:
            raise ValueError("controlled Globus Compute failure")
        return x**2

    def simulator(point):
        return {"f": evaluate(float(point["x"]))}

    def local_sim(H, persis_info, specs, info):
        try:
            value = info["executor"].submit(func=evaluate, app_args=(H["x"][0],)).result(timeout=120)
        except TaskExecutionFailed as exc:
            assert "controlled Globus Compute failure" in str(exc)
            return None, persis_info, TASK_FAILED
        output = np.zeros(1, dtype=specs["out"])
        output["f"] = value
        return output, persis_info

    vocs = VOCS(variables={"x": [-3.0, 3.0]}, objectives={"f": "MINIMIZE"})
    for manager_side in (True, False):
        gen_specs = GenSpecs(generator=PreloadedSampleGenerator([{"x": 2.0}, {"x": -1.0}], vocs=vocs), vocs=vocs)
        settings = LibeSpecs(comms="threads", nworkers=1, disable_resource_manager=True, disable_log_files=True)
        if manager_side:
            sim_specs = SimSpecs(simulator=simulator, vocs=vocs, globus_compute_endpoint=endpoint)
            executor = None
        else:
            sim_specs = SimSpecs(sim_f=local_sim, vocs=vocs)
            executor = GlobusComputeExecutor(endpoint)
        ensemble = Ensemble(sim_specs=sim_specs, gen_specs=gen_specs, libE_specs=settings, executor=executor)
        H, _, flag = ensemble.run(sim_max=2, wallclock_max=240)
        assert H["sim_ended"].all() and H["f"][0] == 4.0
        if manager_side:
            assert flag == 1 and list(H["sim_status"]) == [WORKER_DONE, TASK_FAILED]
        else:
            assert flag == 0 and [t.state for t in executor.list_of_tasks] == ["FINISHED", "FAILED"]


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as patches:
        test_virtual_worker_concurrency(patches, 2, "mpi", False)
    for gest_api in (False, True):
        with pytest.MonkeyPatch.context() as patches:
            test_batches_keep_rows_and_feedback(patches, gest_api)
