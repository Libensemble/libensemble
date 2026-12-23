import os
from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError, Future, TimeoutError
from threading import local
from typing import Any

from libensemble.executors.executor import Application, Executor, ExecutorException, Task, TimeoutExpired
from libensemble.utils.globus_compute import GCSession
from libensemble.utils.timer import TaskTimer


class GlobusComputeTask(Task):
    """A :class:`~libensemble.executors.executor.Task` for a remote Python call.

    Use :meth:`poll` or :meth:`wait` to update task status, and :meth:`result`
    to retrieve the return value or raise a task error. ``RUNNING`` means
    the task has not finished; it does not confirm that execution has started.
    """

    def __init__(self, future, app=None, app_args=None, workerid=None):
        self.id = next(Task.newid)
        self.reset()
        self.timer = TaskTimer()
        self.app = app
        self.app_args = app_args
        self.workerID = workerid
        self._gc_future = future

        worker_name = f"_worker{self.workerID}" if self.workerID else ""
        self.name = Task.prefix + f"_{app.name}{worker_name}_{self.id}"
        self.stdout = ""
        self.stderr = ""
        self.workdir = None
        self.dry_run = False
        self.runline = None
        self.run_attempts = 0
        self.env = {}
        self.ngpus_req = 0

        self.state = "RUNNING"
        self.timer.start()
        self.submit_time = self.timer.tstart

    def poll(self):
        """Update task status without blocking."""
        if self.finished:
            return
        if self._gc_future.done():
            self.wait(timeout=0)
        else:
            self.runtime = self.timer.elapsed

    def wait(self, timeout=None):
        """Wait for completion and update task status without raising remote errors.

        Raise ``TimeoutExpired`` if the wait exceeds *timeout* seconds.
        A wait timeout does not cancel the task.
        """
        if self.finished:
            return
        try:
            # A remote TimeoutError is returned as an exception object, not
            # raised here like a timeout waiting for the future.
            error = self._gc_future.exception(timeout=timeout)
        except TimeoutError:
            raise TimeoutExpired(self.name, timeout) from None
        except CancelledError:
            self.state = "USER_KILLED"
        else:
            self.success = error is None
            self.state = "FINISHED" if self.success else "FAILED"
        self.finished = True
        self.calc_task_timing()

    def kill(self, wait_time=None):
        """Attempt cancellation; *wait_time* is ignored.

        Work already accepted by Globus Compute cannot be stopped by this
        method. ``USER_KILLED`` confirms local cancellation only; it does
        not guarantee that the remote callable will not run.
        """
        GCSession.cancel(self._gc_future)
        self.poll()

    def result(self, timeout=None):
        """Return the remote value or raise a task error.

        Raise ``TimeoutError`` if the wait exceeds *timeout* seconds or
        ``concurrent.futures.CancelledError`` if the task was cancelled.
        To check the libEnsemble state instead, use :meth:`wait` and read
        ``task.state``.
        """
        try:
            return self._gc_future.result(timeout=timeout)
        finally:
            self.poll()

    def running(self):
        self.poll()
        return self.state == "RUNNING"

    def done(self):
        self.poll()
        return self.finished

    def cancelled(self):
        self.poll()
        return self.state == "USER_KILLED"


class GlobusComputeExecutor(Executor):
    """An :class:`~libensemble.executors.executor.Executor` that submits
    Python callables to Globus Compute instead of launching local subprocesses.

    Usage in a top-level script::

        from libensemble.executors.globus_compute_executor import GlobusComputeExecutor

        from libensemble import Ensemble

        exctr = GlobusComputeExecutor(endpoint_id="...")
        ensemble = Ensemble(executor=exctr)

    Inside a local simulator function::

        task = libE_info["executor"].submit(func=my_remote_func, app_args=(x,))
        value = task.result()

    Install ``globus-compute-sdk`` before submitting work. The local simulator
    can poll the libEnsemble manager for a stop signal; the remote callable
    cannot.
    """

    def __init__(self, endpoint_id: str):
        self.manager_signal = None
        self.default_apps: dict[str, Application | None] = {"sim": None, "gen": None}
        self.apps: dict[str, Application] = {}
        self.wait_time = 60
        self.list_of_tasks: list[GlobusComputeTask] = []
        self._worker_context = local()
        self.last_task = 0
        self.base_dir = os.getcwd()

        self.endpoint_id = endpoint_id

    @property
    def workerID(self):
        return getattr(self._worker_context, "worker_id", None)

    @workerID.setter
    def workerID(self, worker_id):
        self._worker_context.worker_id = worker_id

    @property
    def comm(self):
        return getattr(self._worker_context, "comm", None)

    @comm.setter
    def comm(self, comm):
        self._worker_context.comm = comm

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k not in {"_worker_context", "list_of_tasks"}}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._worker_context = local()
        self.list_of_tasks = []

    def register_app(
        self,
        full_path: str,
        app_name: str | None = None,
        calc_type: str | None = None,
        desc: str | None = None,
        precedent: str = "",
        pyobj: Any | None = None,
    ) -> None:
        """Register an application backed by a Python callable (*pyobj*).

        Registration with Globus Compute is deferred until submission.
        Entries without *pyobj* cannot be submitted by this executor; it
        does not launch local executables.
        """
        if calc_type is not None and calc_type not in self.default_apps:
            raise ExecutorException(f"Unrecognized calculation type {calc_type}")
        if not app_name:
            app_name = os.path.split(full_path)[1]

        app = Application(full_path, app_name, calc_type, desc, pyobj, precedent)
        self.apps[app_name] = app

        if calc_type is not None:
            self.default_apps[calc_type] = app

    def submit(
        self,
        calc_type: str | None = None,
        app_name: str | None = None,
        app_args: Sequence[Any] | None = None,
        func: Callable[..., Any] | None = None,
        stdout: str | None = None,
        stderr: str | None = None,
        dry_run: bool = False,
        wait_on_start: bool = False,
        **kwargs,
    ) -> GlobusComputeTask:
        """Submit a function or registered application to Globus Compute.

        Parameters
        ----------
        calc_type : str, optional
            Select the default application for ``"sim"`` or ``"gen"`` when
            neither *func* nor *app_name* is supplied.
        app_name : str, optional
            Name of a previously registered application.
        app_args : optional
            Positional arguments as a non-string sequence, such as a tuple
            or list. ``None`` means no arguments. To pass a single vector
            or string, wrap it in a sequence, e.g. ``(vector,)``.
        func : Callable, optional
            A Python callable to execute remotely. Takes precedence over
            *app_name* / *calc_type*.
        stdout, stderr : str, optional
            Ignored (stubs for API compatibility).
        dry_run : bool, optional
            ``True`` is unsupported and raises ``NotImplementedError``.
        wait_on_start : bool, optional
            ``True`` raises ``NotImplementedError`` because Globus Compute does not report
            when remote execution starts. Use ``task.wait()`` or
            ``task.result()`` to wait for completion.
        **kwargs
            Ignored; these are not forwarded to the remote callable.

        Returns
        -------
        GlobusComputeTask
        """
        if dry_run:
            raise NotImplementedError("dry_run is not supported for GlobusComputeExecutor")

        if wait_on_start:
            raise NotImplementedError("wait_on_start is not supported for GlobusComputeExecutor; use task.wait()")

        if app_args is None:
            args = ()
        elif isinstance(app_args, Sequence) and not isinstance(app_args, (str, bytes, bytearray)):
            args = tuple(app_args)
        else:
            raise TypeError("app_args must be a non-string sequence of positional arguments or None")

        if func is not None:
            name = getattr(func, "__name__", type(func).__name__)
            app = Application(full_path="", name=name, calc_type="sim", pyobj=func)
        elif app_name is not None:
            app = self.get_app(app_name)
        elif calc_type is not None:
            app = self.default_app(calc_type)
        else:
            raise ValueError("One of `func`, `app_name`, or `calc_type` must be provided")

        if app.pyobj is None:
            raise ValueError(f"Application '{app.name}' has no pyobj; use `func=` or register with `pyobj=`")
        if not callable(app.pyobj):
            raise TypeError(f"Application '{app.name}' requires a callable; use `func=` or register with `pyobj=`")

        executor, fid = GCSession.get_or_create(self.endpoint_id, app.pyobj)
        future: Future = executor.submit_to_registered_function(fid, args=args)
        task = GlobusComputeTask(future, app=app, app_args=args, workerid=self.workerID)
        self.list_of_tasks.append(task)
        return task

    def set_workerID(self, workerid) -> None:
        """Sets the worker ID for this executor."""
        self.workerID = workerid

    def set_worker_info(self, comm=None, workerid=None) -> None:
        """Sets worker info for this executor."""
        self.workerID = workerid
        self.comm = comm

    def serial_setup(self):
        pass

    def set_resources(self, resources):
        pass

    def add_platform_info(self, platform_info=None):
        pass

    def set_gen_procs_gpus(self, libE_info):
        pass
