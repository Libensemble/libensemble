import os
import threading


class GCSession:
    """Per-process singleton cache for Globus Compute executors.

    Caches executor instances keyed by endpoint_id, ensuring only one
    executor per endpoint per process. Thread-safe via ``threading.Lock``.
    """

    _instances: dict[str, tuple] = {}
    _lock = threading.Lock()

    @classmethod
    def get_or_create_executor(cls, endpoint_id: str):
        """Get or create a cached executor for the given endpoint.

        Unlike :meth:`get_or_create`, this does **not** register a function.
        """
        with cls._lock:
            if endpoint_id in cls._instances:
                return cls._instances[endpoint_id][0]

            executor = cls._create_executor(endpoint_id)
            cls._instances[endpoint_id] = (executor, {})
            return executor

    @classmethod
    def get_or_create(cls, endpoint_id: str, func):
        """Get or create a cached ``(executor, func_id)`` pair.

        The same callable is registered only once per endpoint and process.
        """
        with cls._lock:
            if endpoint_id not in cls._instances:
                cls._instances[endpoint_id] = (cls._create_executor(endpoint_id), {})
            executor, functions = cls._instances[endpoint_id]
            if func not in functions:
                functions[func] = executor.register_function(func)
            return executor, functions[func]

    @classmethod
    def register_function(cls, endpoint_id: str, func):
        """Register a callable if needed and return ``(executor, func_id)``."""
        return cls.get_or_create(endpoint_id, func)

    @classmethod
    def _create_executor(cls, endpoint_id: str):
        return GCSession.require_sdk()(endpoint_id=endpoint_id)

    @staticmethod
    def require_sdk():
        try:
            from globus_compute_sdk import Executor
        except ModuleNotFoundError as exc:
            if exc.name != "globus_compute_sdk":
                raise
            raise ModuleNotFoundError(
                "Globus Compute requires globus-compute-sdk. Install it with `pip install globus-compute-sdk`.",
                name="globus_compute_sdk",
            ) from exc
        return Executor

    @staticmethod
    def cancel(future):
        """Attempt cancellation before the SDK gives the future a remote task ID."""
        return not future.done() and getattr(future, "task_id", None) is None and future.cancel()

    @classmethod
    def clear(cls):
        """Clear the cache (primarily for testing)."""
        with cls._lock:
            cls._instances.clear()

    @classmethod
    def _reset_after_fork(cls):
        cls._instances = {}
        cls._lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=GCSession._reset_after_fork)
