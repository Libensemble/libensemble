import pickle
import sys
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, TimeoutError
from threading import Barrier
from unittest import mock

import numpy as np
import pytest

from libensemble.executors.executor import Application, Executor, TimeoutExpired
from libensemble.executors.globus_compute_executor import GlobusComputeExecutor, GlobusComputeTask
from libensemble.utils.globus_compute import GCSession


@pytest.fixture(autouse=True)
def clear_session():
    GCSession.clear()
    yield
    GCSession.clear()


@pytest.fixture
def sdk_executor(monkeypatch):
    sdk = mock.Mock()
    sdk.submit_to_registered_function.return_value = Future()
    create = mock.Mock(return_value=sdk)
    monkeypatch.setattr(GCSession, "_create_executor", create)
    return sdk, create


def remote_func(*args):
    return args


def sim_with_executor(H, persis_info, sim_specs, libE_info):
    task = libE_info["executor"].submit(func=remote_func, app_args=(H["x"][0],))
    output = np.zeros(1, dtype=sim_specs["out"])
    output["f"] = task.result()
    return output, persis_info


class TestGCSession:
    def test_get_or_create_executor(self, sdk_executor):
        sdk, create = sdk_executor
        assert GCSession.get_or_create_executor("ep-1") is sdk
        assert GCSession.get_or_create_executor("ep-1") is sdk
        create.assert_called_once_with("ep-1")
        sdk.register_function.assert_not_called()

    def test_get_or_create_caches_by_endpoint_and_callable(self, sdk_executor):
        sdk, create = sdk_executor
        other_sdk = mock.Mock()
        create.side_effect = [sdk, other_sdk]
        sdk.register_function.side_effect = ["fid-1", "fid-2"]
        other_sdk.register_function.return_value = "fid-3"

        def other_func():
            pass

        assert GCSession.get_or_create("ep-1", remote_func) == (sdk, "fid-1")
        assert GCSession.get_or_create("ep-1", other_func) == (sdk, "fid-2")
        assert GCSession.get_or_create("ep-1", remote_func) == (sdk, "fid-1")
        assert GCSession.get_or_create("ep-2", remote_func) == (other_sdk, "fid-3")
        assert GCSession.get_or_create("ep-1", other_func) == (sdk, "fid-2")
        assert sdk.register_function.call_args_list == [mock.call(remote_func), mock.call(other_func)]
        other_sdk.register_function.assert_called_once_with(remote_func)
        assert create.call_args_list == [mock.call("ep-1"), mock.call("ep-2")]

    def test_register_function(self, sdk_executor):
        sdk, _ = sdk_executor
        sdk.register_function.return_value = "fid-99"
        assert GCSession.register_function("ep-1", remote_func) == (sdk, "fid-99")
        assert GCSession.get_or_create("ep-1", remote_func) == (sdk, "fid-99")
        sdk.register_function.assert_called_once_with(remote_func)

    def test_thread_safety(self, sdk_executor):
        sdk, create = sdk_executor
        sdk.register_function.return_value = "fid"

        def access(_):
            assert GCSession.get_or_create_executor("ep-t") is sdk
            return GCSession.get_or_create("ep-t", remote_func)

        with ThreadPoolExecutor(max_workers=10) as pool:
            assert list(pool.map(access, range(100))) == [(sdk, "fid")] * 100
        create.assert_called_once_with("ep-t")
        sdk.register_function.assert_called_once_with(remote_func)


class TestGlobusComputeTask:
    @pytest.fixture
    def future(self):
        return Future()

    @pytest.fixture
    def task(self, future):
        return GlobusComputeTask(future, app=Application("", name="remote", pyobj=remote_func))

    def test_pending(self, task):
        assert task.state == "RUNNING"
        assert task.running()
        assert not task.done()
        assert not task.finished

    def test_result(self, task, future):
        value = {"answer": 42}
        future.set_result(value)
        assert task.result(timeout=0) is value
        assert task.done()
        assert task.success
        assert task.state == "FINISHED"
        assert task.total_time is not None

    @pytest.mark.parametrize("error", [RuntimeError("boom"), TimeoutError("remote timeout")])
    def test_wait_failure_and_result_exception(self, task, future, error):
        future.set_exception(error)
        assert task.wait(timeout=0) is None
        assert task.finished
        assert not task.success
        assert task.state == "FAILED"
        with pytest.raises(type(error)) as exc:
            task.result(timeout=0)
        assert exc.value is error

    def test_wait_timeout(self, task, future):
        with pytest.raises(TimeoutExpired, match="timed out"):
            task.wait(timeout=0)
        with pytest.raises(TimeoutError):
            task.result(timeout=0)
        assert task.running()
        assert not task.finished
        future.set_result(None)
        task.wait(timeout=0)
        assert task.state == "FINISHED"

    def test_kill_cancellable(self, task, future):
        task.kill()
        assert future.cancelled()
        assert task.cancelled()
        assert task.finished
        assert not task.success
        assert task.state == "USER_KILLED"
        with pytest.raises(CancelledError):
            task.result()

    def test_kill_refused(self, task, future):
        assert future.set_running_or_notify_cancel()
        task.kill()
        assert not task.cancelled()
        assert not task.finished
        assert task.state == "RUNNING"
        future.set_result(42)
        assert task.result() == 42

    def test_kill_after_service_acknowledgment(self, task, future):
        # ComputeFuture can still be locally cancellable after assignment of a
        # service-side task ID, but doing so would lose the result, not stop work.
        future.task_id = "remote-task-id"
        task.kill()
        assert not future.cancelled()
        assert not task.finished
        future.set_result(42)
        assert task.result() == 42

    def test_kill_completed(self, task, future):
        future.set_result(42)
        task.kill()
        assert task.state == "FINISHED"
        assert task.success
        assert not task.cancelled()
        assert task.result() == 42


class TestGlobusComputeExecutor:
    def test_init_is_lazy_and_does_not_auto_register(self, sdk_executor):
        _, create = sdk_executor
        previous_executor = Executor.executor
        exctr = GlobusComputeExecutor(endpoint_id="ep-test")
        assert exctr.endpoint_id == "ep-test"
        assert exctr.workerID is None
        assert Executor.executor is previous_executor
        create.assert_not_called()

    @pytest.mark.parametrize(
        "app_args, expected",
        [
            (None, ()),
            ([], ()),
            (([1, 2],), ([1, 2],)),
            (["hello", 2], ("hello", 2)),
        ],
    )
    def test_submit_with_func(self, sdk_executor, app_args, expected):
        sdk, _ = sdk_executor
        sdk.register_function.return_value = "fid"
        exctr = GlobusComputeExecutor(endpoint_id="ep-test")

        task = exctr.submit(func=remote_func, app_args=app_args)
        assert isinstance(task, GlobusComputeTask)
        assert task.app.name == "remote_func"
        assert task.app_args == expected
        assert exctr.list_of_tasks == [task]
        sdk.register_function.assert_called_once_with(remote_func)
        sdk.submit_to_registered_function.assert_called_once_with("fid", args=expected)

    @pytest.mark.parametrize("app_args", ["hello", b"hello", bytearray(b"hello"), 42, {"a": 1}, {1, 2}])
    def test_invalid_app_args(self, sdk_executor, app_args):
        _, create = sdk_executor
        exctr = GlobusComputeExecutor(endpoint_id="ep-test")
        with pytest.raises(TypeError, match="app_args.*non-string sequence"):
            exctr.submit(func=remote_func, app_args=app_args)
        create.assert_not_called()

    @pytest.mark.parametrize("selector", [{"app_name": "myapp"}, {"calc_type": "sim"}])
    def test_submit_with_registered_app_pyobj(self, sdk_executor, selector):
        sdk, create = sdk_executor
        sdk.register_function.return_value = "fid-app"
        exctr = GlobusComputeExecutor(endpoint_id="ep-test")
        exctr.register_app("/fake/path", app_name="myapp", calc_type="sim", pyobj=remote_func)
        create.assert_not_called()

        task = exctr.submit(**selector)
        assert task.app.name == "myapp"
        sdk.register_function.assert_called_once_with(remote_func)
        sdk.submit_to_registered_function.assert_called_once_with("fid-app", args=())

    def test_submit_without_func_or_app_raises(self):
        exctr = GlobusComputeExecutor(endpoint_id="ep-test")
        with pytest.raises(ValueError, match="must be provided"):
            exctr.submit()

    def test_register_app_no_pyobj(self):
        exctr = GlobusComputeExecutor(endpoint_id="ep-test")
        exctr.register_app("/bin/echo", app_name="echo", calc_type="sim")
        with pytest.raises(ValueError, match="no pyobj"):
            exctr.submit(app_name="echo")

    @pytest.mark.parametrize("flag", ["dry_run", "wait_on_start"])
    def test_unsupported_submit_flags(self, sdk_executor, flag):
        _, create = sdk_executor
        exctr = GlobusComputeExecutor(endpoint_id="ep-test")
        with pytest.raises(NotImplementedError, match=flag):
            exctr.submit(func=remote_func, **{flag: True})
        create.assert_not_called()

    def test_cache_shared_across_wrappers(self, sdk_executor):
        sdk, create = sdk_executor
        sdk.register_function.return_value = "fid"
        first = GlobusComputeExecutor(endpoint_id="ep-test")
        second = GlobusComputeExecutor(endpoint_id="ep-test")
        first.submit(func=remote_func)
        second.submit(func=remote_func)
        create.assert_called_once_with("ep-test")
        sdk.register_function.assert_called_once_with(remote_func)
        assert sdk.submit_to_registered_function.call_count == 2

    def test_missing_sdk(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "globus_compute_sdk", None)
        exctr = GlobusComputeExecutor(endpoint_id="ep-test")
        with pytest.raises(ModuleNotFoundError, match=r"pip install globus-compute-sdk"):
            exctr.submit(func=remote_func)

    def test_worker_context_is_thread_local_and_not_pickled(self):
        executor = GlobusComputeExecutor(endpoint_id="ep-test")
        barrier = Barrier(2, timeout=5)

        def check_worker(worker_id):
            comm = object()
            executor.set_worker_info(comm, worker_id)
            barrier.wait()
            assert executor.workerID == worker_id and executor.comm is comm

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(check_worker, (1, 2)))
        executor.set_worker_info(lambda: None, 3)
        restored = pickle.loads(pickle.dumps(executor))
        assert restored.endpoint_id == executor.endpoint_id
        assert restored.workerID is None and restored.comm is None

    def test_explicit_executor_reaches_local_simulator(self, sdk_executor, monkeypatch, tmp_path):
        from gest_api.vocs import VOCS

        from libensemble import Ensemble
        from libensemble.gen_classes.preloaded import PreloadedSampleGenerator
        from libensemble.specs import GenSpecs, LibeSpecs, SimSpecs

        sdk, _ = sdk_executor
        sdk.register_function.return_value = "fid"
        sdk.submit_to_registered_function.return_value.set_result(42)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(Executor, "executor", None)
        exctr = GlobusComputeExecutor(endpoint_id="ep-test")
        vocs = VOCS(variables={"x": [0.0, 1.0]}, objectives={"f": "MINIMIZE"})

        ensemble = Ensemble(
            executor=exctr,
            libE_specs=LibeSpecs(
                comms="threads",
                nworkers=1,
                disable_log_files=True,
                disable_resource_manager=True,
                final_gen_send=True,
            ),
            sim_specs=SimSpecs(sim_f=sim_with_executor, inputs=["x"], outputs=[("f", float)]),
            gen_specs=GenSpecs(generator=PreloadedSampleGenerator([{"x": 0.5}], vocs=vocs), vocs=vocs),
        )
        history, _, flag = ensemble.run(sim_max=1)
        assert flag == 0
        assert history["f"][0] == 42.0
        assert history["sim_ended"][0]
        assert len(exctr.list_of_tasks) == 1
        sdk.submit_to_registered_function.assert_called_once_with("fid", args=(0.5,))
