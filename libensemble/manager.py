"""
libEnsemble manager routines
============================
"""

import concurrent.futures
import cProfile
import glob
import inspect
import logging
import os
import platform
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from numpy.lib.recfunctions import repack_fields

from libensemble.comms.comms import CommFinishedException, QCommThread
from libensemble.comms.logs import LogConfig
from libensemble.executors.executor import Executor
from libensemble.message_numbers import (
    CACHE_RETRIEVE,
    EVAL_GEN_TAG,
    EVAL_SIM_TAG,
    FINISHED_PERSISTENT_GEN_TAG,
    FINISHED_PERSISTENT_SIM_TAG,
    MAN_SIGNAL_FINISH,
    MAN_SIGNAL_KILL,
    PERSIS_STOP,
    STOP_TAG,
    TASK_FAILED,
    TASK_FAILED_TO_START,
    WORKER_DONE,
    WORKER_KILL_ON_TIMEOUT,
    calc_status_strings,
    calc_type_strings,
)
from libensemble.resources.resources import Resources
from libensemble.tools.fields_keys import protected_libE_fields
from libensemble.tools.tools import _USER_CALC_DIR_WARNING
from libensemble.utils.globus_compute import GCSession
from libensemble.utils.misc import _WorkerIndexer, extract_H_ranges
from libensemble.utils.output_directory import EnsembleDirectory
from libensemble.utils.timer import Timer
from libensemble.worker import Worker, WorkerErrMsg, worker_main

logger = logging.getLogger(__name__)
# For debug messages - uncomment
# logger.setLevel(logging.DEBUG)


class ManagerException(Exception):
    """Exception raised by the Manager"""


class WorkerException(Exception):
    """Exception raised on abort signal from worker"""


class LoggedException(Exception):
    """Raise exception for handling without re-logging"""


def report_worker_exc(wrk_exc: Exception | None = None) -> None:
    """Write worker exception to log"""
    if wrk_exc is not None:
        from_line, msg, exc = wrk_exc.args
        logger.error(f"---- {from_line} ----")
        logger.error(f"Message: {msg}")
        logger.error(exc)


def manager_main(
    hist,
    libE_specs: dict,
    alloc_specs: dict,
    sim_specs: dict,
    gen_specs: dict,
    exit_criteria: dict,
    persis_info: dict,
    wcomms: list = [],
) -> tuple[dict, int, int]:
    """Manager routine to coordinate the generation and simulation evaluations

    Parameters
    ----------

    hist: :obj:`libensemble.history.History`
        A libEnsemble history type object.

    libE_specs: :obj:`dict`
        Specifications for libEnsemble

    alloc_specs: :obj:`dict`
        Specifications for the allocation function

    sim_specs: :obj:`dict`
        Specifications for the simulation function

    gen_specs: :obj:`dict`
        Specifications for the generator function

    exit_criteria: :obj:`dict`
        Criteria for libEnsemble to stop a run

    persis_info: :obj:`dict`
        Persistent information to be passed between user functions

    wcomms: :obj:`list`, Optional
        A list of comm type objects for each worker. Default is an empty list.
    """
    if libE_specs.get("profile"):
        pr = cProfile.Profile()
        pr.enable()

    if "in" not in gen_specs:
        gen_specs["in"] = []

    # Send dtypes to workers
    dtypes = {
        EVAL_SIM_TAG: repack_fields(hist.H[sim_specs["in"]]).dtype,
        EVAL_GEN_TAG: repack_fields(hist.H[gen_specs["in"]]).dtype,
    }

    for wcomm in wcomms:
        wcomm.send(0, dtypes)

    if libE_specs.get("use_workflow_dir"):
        for wcomm in wcomms:
            wcomm.send(0, libE_specs.get("workflow_dir_path"))

    # Set up and run manager
    mgr = Manager(hist, libE_specs, alloc_specs, sim_specs, gen_specs, exit_criteria, wcomms)
    result = mgr.run(persis_info)

    if libE_specs.get("profile"):
        pr.disable()
        profile_stats_fname = "manager.prof"
        pr.dump_stats(profile_stats_fname)

    return result


def filter_nans(array: npt.NDArray) -> npt.NDArray:
    """Filters out NaNs from a numpy array"""
    return array[~np.isnan(array)]


_WALLCLOCK_MSG_ALL_RETURNED = """
Termination due to wallclock_max has occurred.
All completed work has been returned.
Posting kill messages for all workers.
"""

_WALLCLOCK_MSG_ACTIVE = """
Termination due to wallclock_max has occurred.
Some issued work has not been returned.
Posting kill messages for all workers.
"""


class Manager:
    """Manager class for libensemble."""

    worker_dtype = [
        ("worker_id", int),
        ("gen_worker", bool),
        ("active", int),
        ("persis_state", int),
        ("active_recv", bool),
        ("gen_started_time", float),
    ]

    def _run_additional_worker(self, hist, sim_specs, gen_specs, libE_specs):
        dtypes = {
            EVAL_SIM_TAG: repack_fields(hist.H[sim_specs["in"]]).dtype,
            EVAL_GEN_TAG: repack_fields(hist.H[gen_specs["in"]]).dtype,
        }
        local_worker_comm = QCommThread(
            worker_main,
            libE_specs["nworkers"] if libE_specs.get("_gc_only") else len(self.wcomms),
            sim_specs,
            gen_specs,
            libE_specs,
            0,
            False,
            Resources.resources,
            Executor.executor,
        )
        local_worker_comm.run()
        local_worker_comm.send(0, dtypes)
        if libE_specs.get("use_workflow_dir"):
            local_worker_comm.send(0, libE_specs.get("workflow_dir_path"))
        return local_worker_comm

    def __init__(
        self,
        hist,
        libE_specs: dict,
        alloc_specs: dict,
        sim_specs: dict,
        gen_specs: dict,
        exit_criteria: dict,
        wcomms: list = [],
    ):
        """Initializes the manager"""
        timer = Timer()
        timer.start()
        self.date_start = timer.date_start.replace(" ", "_")
        self.safe_mode = libE_specs.get("safe_mode")
        self.use_cache = libE_specs.get("cache_long_sims")
        self.kill_canceled_sims = libE_specs.get("kill_canceled_sims")
        self.hist = hist
        self.hist.safe_mode = self.safe_mode
        self.libE_specs = libE_specs
        self.alloc_specs = alloc_specs
        self.sim_specs = sim_specs
        self.gen_specs = gen_specs
        self.exit_criteria = exit_criteria
        self.elapsed = lambda: timer.elapsed
        self._service_idle_start: float | None = None  # service_mode idle tracker
        self.wcomms = wcomms
        self.WorkerExc = False
        self.persis_pending: list[int] = []
        self.live_data = libE_specs.get("live_data")
        if self.use_cache:
            self.hist.init_cache(
                self.libE_specs.get("cache_name"),
                self.libE_specs.get("cache_dir"),
                spec_hash=self.libE_specs.get("_spec_hash"),
                min_runtime=self.libE_specs.get("cache_min_runtime", 1.0),
            )
        self.from_cache: Any = None
        self.cache_hit = False

        dyn_keys = ("resource_sets", "num_procs", "num_gpus")
        dyn_keys_in_H = any(k in self.hist.H.dtype.names for k in dyn_keys)
        self.use_resource_sets = not libE_specs.get("_gc_only") and (
            dyn_keys_in_H or self.libE_specs.get("num_resource_sets")
        )
        self.gen_num_procs = libE_specs.get("gen_num_procs", 0)
        self.gen_num_gpus = libE_specs.get("gen_num_gpus", 0)

        self.term_tests = [
            (2, "wallclock_max", self.term_test_wallclock),
            (1, "sim_max", self.term_test_sim_max),
            (1, "gen_max", self.term_test_gen_max),
            (1, "stop_val", self.term_test_stop_val),
        ]

        if libE_specs.get("_gc_only"):
            self._init_gc()

        gen_on_worker = self.libE_specs.get("gen_on_worker", False)
        len_W = len(self.wcomms) + 1 - gen_on_worker  # if gen_on_worker, len_W = len(self.wcomms)

        self.W = np.zeros(len_W, dtype=Manager.worker_dtype)
        if gen_on_worker:
            self.W["worker_id"] = np.arange(len(self.wcomms)) + 1  # [1, 2, 3, ...]
        else:
            self.W["worker_id"] = np.arange(len(self.wcomms) + 1)  # [0, 1, 2, ...]
            self.W[0]["gen_worker"] = True
            local_worker_comm = self._run_additional_worker(hist, sim_specs, gen_specs, libE_specs)
            self.wcomms = [local_worker_comm] + self.wcomms

        if libE_specs.get("_gc_only"):
            n_virtual = libE_specs["nworkers"]
            virtual_W = np.zeros(n_virtual, dtype=Manager.worker_dtype)
            start_id = len(self.W)
            virtual_W["worker_id"] = np.arange(start_id, start_id + n_virtual)
            virtual_W["gen_worker"] = False
            self.W = np.concatenate([self.W, virtual_W])
            self.wcomms = self.wcomms + [None] * n_virtual

        self.W = _WorkerIndexer(self.W, 1 - gen_on_worker)  # if gen on worker, then no additional worker
        self.wcomms = _WorkerIndexer(self.wcomms, 1 - gen_on_worker)  # type: ignore[assignment]

        temp_EnsembleDirectory = EnsembleDirectory(libE_specs=libE_specs)
        self.resources = Resources.resources
        self.scheduler_opts = self.libE_specs.get("scheduler_opts", {})
        if self.resources is not None:
            gresource = self.resources.glob_resources
            self.scheduler_opts = gresource.update_scheduler_opts(self.scheduler_opts)
            if self.resources.resource_manager is not None and self.resources.resource_manager.rsets_sizing_msg:
                logger.info(self.resources.resource_manager.rsets_sizing_msg)
            self._check_gpu_sharing(gresource)

        for wrk in self.W:
            if wrk["worker_id"] in self.libE_specs.get("gen_workers", []):
                wrk["gen_worker"] = True

        try:
            temp_EnsembleDirectory.make_copyback()
        except AssertionError as e:  # Ensemble dir exists and isn't empty.
            logger.manager_warning(_USER_CALC_DIR_WARNING.format(temp_EnsembleDirectory.ensemble_dir))  # type: ignore
            self._kill_workers()
            raise ManagerException(
                "Manager errored on initialization",
                "Ensemble directory already existed and wasn't empty.",
                "To reuse ensemble dir, set libE_specs['reuse_output_dir'] = True",
                e,
            )

    def _check_gpu_sharing(self, gresource) -> None:
        """Warn about gpu_sharing_factor configurations that will not share GPUs as intended"""
        sf = gresource.gpu_sharing_factor
        if sf <= 1:
            return
        if not gresource.gpus_avail_per_node:
            logger.manager_warning(f"gpu_sharing_factor={sf} is set, but no GPUs were detected. It will be ignored.")
        elif "num_gpus" not in self.hist.H.dtype.names and not self.gen_num_gpus:
            logger.manager_warning(
                f"gpu_sharing_factor={sf} is set, but tasks do not request GPUs. For best GPU utilization, "
                "tasks should request GPUs via a 'num_gpus' field in gen_specs['out'] (or 'gen_num_gpus' "
                "for generators). Without GPU requests, tasks are not placed by GPU share and GPUs may be underused."
            )

    # --- Termination logic routines

    def term_test_wallclock(self, max_elapsed: int) -> bool:
        """Checks against wallclock timeout"""
        return self.elapsed() >= max_elapsed

    def term_test_sim_max(self, sim_max: int) -> bool:
        """Checks against max simulations"""
        return self.hist.sim_ended_count >= sim_max + self.hist.sim_ended_offset

    def term_test_gen_max(self, gen_max: int) -> bool:
        """Checks against max generator calls"""
        return self.hist.index >= gen_max + self.hist.gen_informed_offset

    def term_test_stop_val(self, stop_val: Any) -> bool:
        """Checks against stop value criterion"""
        key, val = stop_val
        H = self.hist.H
        ended = H["sim_ended"]
        if self.libE_specs.get("_gc_only"):
            ended = ended & ~np.isin(H["sim_status"], (TASK_FAILED, TASK_FAILED_TO_START, MAN_SIGNAL_KILL))
        return np.any(filter_nans(H[key][ended]) <= val)

    def term_test(self, logged: bool = True) -> bool | int:
        """Checks termination criteria"""
        for retval, key, testf in self.term_tests:
            if key in self.exit_criteria:
                if testf(self.exit_criteria[key]):
                    if logged:
                        logger.info(f"Term test tripped: {key}")
                    return retval
        return 0

    # --- Low-level communication routines

    def _kill_workers(self) -> None:
        """Kills the workers"""
        for w in self.W["worker_id"]:
            if self.wcomms[w] is not None:
                self.wcomms[w].send(STOP_TAG, MAN_SIGNAL_FINISH)

    def _clean_up_thread(self) -> None:
        if 0 in self.W["worker_id"]:
            self.wcomms[0].result()

    # --- Checkpointing logic

    def _get_date_start_str(self) -> str:
        """Get timestamp for workflow start, for saving History"""
        date_start = self.date_start + "_"
        if platform.system() == "Windows":
            date_start = date_start.replace(":", "-")  # ":" is invalid in windows filenames
        if not self.libE_specs["save_H_with_date"]:
            date_start = ""
        return date_start

    def _save_every_k(self, fname: str, count: int, k: int, complete: bool) -> None:
        """Saves history every kth step"""
        if not complete:
            count = k * (count // k)
        date_start = self._get_date_start_str()

        filename = fname.format(self.libE_specs["H_file_prefix"], date_start, count)
        if (not os.path.isfile(filename) and count > 0) or complete:
            for old_file in glob.glob(fname.format(self.libE_specs["H_file_prefix"], date_start, "*")):
                os.remove(old_file)
            np.save(filename, self.hist.trim_H())

    def _save_every_k_sims(self, complete: bool) -> None:
        """Saves history every kth sim step"""
        self._save_every_k(
            str(Path(self.libE_specs["workflow_dir_path"]) / "{}_{}after_sim_{}.npy"),
            self.hist.sim_ended_count,
            self.libE_specs["save_every_k_sims"],
            complete,
        )

    def _save_every_k_gens(self, complete: bool) -> None:
        """Saves history every kth gen step"""
        self._save_every_k(
            str(Path(self.libE_specs["workflow_dir_path"]) / "{}_{}after_gen_{}.npy"),
            self.hist.index,
            self.libE_specs["save_every_k_gens"],
            complete,
        )

    def _init_every_k_save(self, complete=False) -> None:
        force_final = complete and not self.libE_specs.get("save_every_k_gens")
        if self.libE_specs.get("save_every_k_sims") or force_final:
            self._save_every_k_sims(complete)
        if self.libE_specs.get("save_every_k_gens"):
            self._save_every_k_gens(complete)

    # --- Handle outgoing messages to workers (work orders from alloc)

    def _check_work_order(self, Work: dict, w: int, force: bool = False) -> None:
        """Checks validity of an allocation function order"""
        # assert w != 0, "Can't send to worker 0; this is the manager."
        if self.W[w]["active_recv"]:
            assert "active_recv" in Work["libE_info"], (
                "Messages to a worker in active_recv mode should have active_recv"
                f"set to True in libE_info. Work['libE_info'] is {Work['libE_info']}"
            )
        else:
            if not force:
                assert not self.W[w]["active"], (
                    "Allocation function requested work be sent to worker %d, an already active worker." % w
                )
        work_rows = Work["libE_info"]["H_rows"]
        if len(work_rows):
            work_fields = set(Work["H_fields"])

            assert len(work_fields), (
                f"Allocation function requested rows={work_rows} be sent to worker={w}, "
                "but requested no fields to be sent."
            )
            hist_fields = self.hist.H.dtype.names
            diff_fields = list(work_fields.difference(hist_fields))

            assert not diff_fields, f"Allocation function requested invalid fields {diff_fields} be sent to worker={w}."

    def _set_resources(self, Work: dict, w: int) -> None:
        """Check rsets given in Work match rsets assigned in resources.

        If rsets are not assigned, then assign using default mapping
        """
        resource_manager = self.resources.resource_manager  # type: ignore
        if resource_manager is None:
            return

        rset_req = Work["libE_info"].get("rset_team")

        if rset_req is None:
            rset_team = []
            default_rset = resource_manager.index_list[w]  # type: ignore
            if default_rset is not None:
                rset_team.append(default_rset)
            Work["libE_info"]["rset_team"] = rset_team

        resource_manager.assign_rsets(Work["libE_info"]["rset_team"], w)  # type: ignore

    def _freeup_resources(self, w: int) -> None:
        """Free up resources assigned to the worker"""
        if self.resources:
            self.resources.resource_manager.free_rsets(w)  # type: ignore

    def _ensure_sim_id_in_persis_in(self, D: npt.NDArray) -> None:
        """Add sim_id to gen_specs persis_in if generator output contains sim_id (gest-api style generators only)"""
        if self.gen_specs.get("generator") and len(D) > 0 and "sim_id" in D.dtype.names:
            if "persis_in" not in self.gen_specs:
                self.gen_specs["persis_in"] = []
            if "sim_id" not in self.gen_specs["persis_in"]:
                self.gen_specs["persis_in"].append("sim_id")

    def _find_cache_match(self, work_row: int, cache: npt.NDArray, new_dtype: np.dtype) -> int:
        """Return the index of the first cache row that matches the work row for all outbound sim fields.

        Vectorizes the comparison across the full cache axis per field, short-circuiting as soon
        as any field eliminates all remaining candidates.  Returns -1 when no match is found.
        """
        mask = np.ones(len(cache), dtype=bool)
        for f in np.dtype(new_dtype).names:
            cf = cache[f]
            hf = self.hist.H[f][work_row]
            try:
                atol = self.libE_specs.get("cache_tolerances", {}).get(f, 0.0)
                if cf.ndim == 1:
                    mask &= np.isclose(cf, hf, rtol=0.0, atol=atol)
                else:
                    mask &= np.all(np.isclose(cf, hf, rtol=0.0, atol=atol), axis=tuple(range(1, cf.ndim)))
            except (TypeError, ValueError):
                # object or non-numeric dtype: fall back to element-wise equality
                mask &= np.array([c == hf for c in cf])
            if not mask.any():
                return -1
        return int(np.argmax(mask)) if mask.any() else -1

    def _update_local_entry_from_cache(
        self, cache_row: npt.NDArray, work_row: int, new_dtype: np.dtype, w: int, dtype_with_idx: np.dtype
    ) -> npt.NDArray:
        """Create a local record for a cached result."""
        from_cache_entry = np.empty(1, dtype=dtype_with_idx)
        from_cache_entry["H_row"] = work_row  # log this for later checking if outbound rows are already cached
        from_cache_entry["worker_id"] = w  # used to simulate the worker sending back work that actually came from cache
        for field in cache_row.dtype.names:
            from_cache_entry[field] = cache_row[field]
        return from_cache_entry

    def _cache_scan(
        self, cache: npt.NDArray, Work: dict, w: int, dtype_with_idx: np.dtype, new_dtype: np.dtype
    ) -> list[int]:
        """
        Check work rows against the cache and return the rows with cached results.

        Each H_row in the work order is compared against the full cache array in a vectorized
        manner (one NumPy operation per field across all cache rows) rather than iterating over
        cache rows one at a time.  A set tracks already-matched rows for O(1) membership tests.
        """
        self.cache_timer = Timer()
        matches = []
        entries = []
        # worker_id == 0 means an uninitialised (blank) slot; filter those out.
        # H_row 0 is a valid row index so we cannot use >= 0 as the sentinel.
        seen_rows: set[int] = (
            set(self.from_cache["H_row"][self.from_cache["worker_id"] > 0]) if self.from_cache is not None else set()
        )
        with self.cache_timer:
            for work_row in Work["libE_info"]["H_rows"]:  # used to compare H entries against the cache
                if work_row in seen_rows:
                    continue
                match_idx = self._find_cache_match(work_row, cache, new_dtype)
                if match_idx >= 0:
                    entries.append(
                        self._update_local_entry_from_cache(cache[match_idx], work_row, new_dtype, w, dtype_with_idx)
                    )
                    matches.append(work_row)
                    seen_rows.add(work_row)
        if entries:
            new_entries = np.concatenate(entries)
            self.from_cache = new_entries if self.from_cache is None else np.concatenate((self.from_cache, new_entries))
            self.cache_hit = True
        return matches

    def _update_state_from_cache(self, Work: dict, work_rows: npt.NDArray, w: int, new_dtype: np.dtype) -> None:
        """Retrieve saved cache from history, create local record-array qof matching cache entries.

        The `from_cache` local record contains cache entries and the workerID and H_rows they are associated with, had
        they been sent to a worker.

        Cache entries *must* be associated with the preempted outbound worker and H_rows because those values
        are always associated with actual inbound results. Later on, when we iterate over the cache for entries that
        could've been sent to a worker (but weren't), we'll process that entry as though it came from that worker,
        with those H_rows.
        """

        cache = self.hist.get_shelved_sims()

        # our local record resembles the cache, but additionally with the worker_id and H_row from the alloc_f
        dtype_with_idx = np.dtype(cache.dtype.descr + np.dtype([("H_row", int), ("worker_id", int)]).descr)

        return self._cache_scan(cache, Work, w, dtype_with_idx, new_dtype)

    def _send_work_order(self, Work: dict, w: int) -> None:
        """Sends an allocation function order to a worker"""
        logger.debug(f"Manager sending work unit to worker {w}")

        work_rows = Work["libE_info"]["H_rows"]
        new_dtype = [(name, self.hist.H.dtype.fields[name][0]) for name in Work["H_fields"]]

        cached_rows = set()
        if self.use_cache and Work["tag"] == EVAL_SIM_TAG and len(work_rows) and self.hist.cache_set:
            cached_rows = set(self._update_state_from_cache(Work, work_rows, w, new_dtype))

        if self.resources:
            self._set_resources(Work, w)

        if Work["tag"] == EVAL_GEN_TAG:
            self.W[w]["gen_started_time"] = time.time()
            self.wcomms[w].send(Work["tag"], Work)

        work_name = calc_type_strings[Work["tag"]]
        if self.cache_hit:
            logger.debug(
                f"Manager retrieved {work_name} work for worker {w} from cache. Rows {extract_H_ranges(Work) or None}"
            )
        else:
            logger.debug(f"Manager sending {work_name} work to worker {w}. Rows {extract_H_ranges(Work) or None}")

        Work_to_send = Work
        if cached_rows:
            work_rows = [row for row in work_rows if row not in cached_rows]
            if not work_rows and Work["tag"] == EVAL_SIM_TAG:
                logger.debug("Manager skipping sending *all* work to worker %s due to cache", w)
                return
            Work_to_send = Work.copy()
            Work_to_send["libE_info"] = Work["libE_info"].copy()
            Work_to_send["libE_info"]["H_rows"] = work_rows

        if Work["tag"] == PERSIS_STOP:
            # Always send the PERSIS_STOP meta-message, even with zero work_rows, so a
            # persistent worker's blocking recv() is unblocked. Otherwise a final_gen_send
            # with nothing left to forward (e.g., a service_mode idle shutdown) leaves the
            # worker waiting on a message that never arrives.
            self.wcomms[w].send(Work["tag"], Work_to_send)

        if len(work_rows):
            H_to_be_sent = np.empty(len(work_rows), dtype=new_dtype)
            for i, row in enumerate(work_rows):
                H_to_be_sent[i] = repack_fields(self.hist.H[Work["H_fields"]][row])

            if Work["tag"] == EVAL_SIM_TAG:
                self.wcomms[w].send(Work["tag"], Work_to_send)
            self.wcomms[w].send(0, H_to_be_sent)

    def _update_state_on_alloc(self, Work: dict, w: int):
        """Updates a workers' active/idle status following an allocation order"""

        self.W[w]["active"] = Work["tag"]
        if "persistent" in Work["libE_info"]:
            self.W[w]["persis_state"] = Work["tag"]
            if Work["libE_info"].get("active_recv", False):
                self.W[w]["active_recv"] = True
        else:
            assert "active_recv" not in Work["libE_info"], "active_recv worker must also be persistent"

        work_rows = Work["libE_info"]["H_rows"]
        if Work["tag"] == EVAL_SIM_TAG:
            self.hist.update_history_x_out(work_rows, w, self.kill_canceled_sims)
        elif Work["tag"] == EVAL_GEN_TAG:
            self.hist.update_history_to_gen(work_rows)

    # --- Handle incoming messages from workers

    def _receive_from_workers_or_cache(self, persis_info: dict) -> dict:
        """
        Two stage process of handling either:
        1. Messages that could've been sent to a worker, but are already in the cache.
        2. Messages that have been sent by a worker.

        1.
        If the cache is not empty, the cache is scanned for messages that could've been sent.
        Messages are processed as though they came from their corresponding worker. The local
        record of the cache is then cleared to prevent duplicate processing.

        2.
        Receives calculation output from workers. Loops over all
        active workers and probes to see if worker is ready to
        communticate. If any output is received, all other workers are
        looped back over.
        """
        time.sleep(0.0001)  # Critical for multiprocessing performance

        # Process messages from the cache
        if self.cache_hit:
            self.cache_hit = False
            for w in np.unique(self.from_cache["worker_id"]):
                if w > 0:  # actual cache entry - not blank. assuming w0 gets no sim work
                    self._handle_msg_from_worker(persis_info, w, process_cache=True)
            self.from_cache = None

        # Process messages from workers
        new_stuff = True
        while new_stuff:
            new_stuff = False
            for w in self.W["worker_id"]:
                if self.wcomms[w].mail_flag():
                    new_stuff = True
                    self._handle_msg_from_worker(persis_info, w)

        self._init_every_k_save()
        return persis_info

    def _update_state_on_worker_msg(self, persis_info: dict, D_recv: dict, w: int) -> None:
        """Updates history and worker info on worker message"""
        calc_type = D_recv["calc_type"]
        calc_status = D_recv["calc_status"]

        keep_state = D_recv["libE_info"].get("keep_state", False)
        if (w not in self.persis_pending and not self.W[w]["active_recv"] and not keep_state) or self.WorkerExc:
            self.W[w]["active"] = 0

        if calc_status in [FINISHED_PERSISTENT_SIM_TAG, FINISHED_PERSISTENT_GEN_TAG]:
            final_data = D_recv.get("calc_out", None)
            if isinstance(final_data, np.ndarray):
                if calc_status is FINISHED_PERSISTENT_GEN_TAG:
                    self._ensure_sim_id_in_persis_in(final_data)
                    self.hist.update_history_x_in(w, final_data, self.W[w]["gen_started_time"])
                elif calc_status is FINISHED_PERSISTENT_SIM_TAG:
                    self.hist.update_history_f(D_recv, self.kill_canceled_sims)
            self.W[w]["persis_state"] = 0
            if self.W[w]["active_recv"]:
                self.W[w]["active"] = 0
                self.W[w]["active_recv"] = False
            if w in self.persis_pending:
                self.persis_pending.remove(w)
                self.W[w]["active"] = 0
            self._freeup_resources(w)
        else:
            if calc_type == EVAL_SIM_TAG:
                try:
                    self.hist.update_history_f(D_recv, self.kill_canceled_sims)
                except AttributeError as e:
                    if self.WorkerExc:
                        logger.debug(f"Manager ignoring secondary data error from worker {w} during shutdown: {e}")
                    else:
                        self.WorkerExc = True
                        self._kill_workers()
                        raise WorkerException(
                            f"Error in data from worker {w}", str(e), traceback.format_exc()
                        ) from None
            if calc_type == EVAL_GEN_TAG:
                D = D_recv["calc_out"]
                self._ensure_sim_id_in_persis_in(D)
                self.hist.update_history_x_in(w, D, self.W[w]["gen_started_time"])
                assert (
                    len(D_recv["calc_out"]) or np.any(self.W["active"]) or self.W[w]["persis_state"]
                ), "Gen must return work when is is the only thing active and not persistent."
            if "libE_info" in D_recv and "persistent" in D_recv["libE_info"]:
                # Now a waiting, persistent worker
                self.W[w]["persis_state"] = D_recv["calc_type"]
            else:
                self._freeup_resources(w)

        if self.live_data is not None:
            self.live_data.live_update(self.hist)

        if D_recv.get("persis_info"):
            persis_info.setdefault(int(w), {}).update(D_recv["persis_info"])

    def _create_simulated_D_recv(self, w: int) -> dict:
        """Create a simulated worker message containing the cache entry instead of a message from a worker."""

        cache_entry_by_worker = self.from_cache[self.from_cache["worker_id"] == w]
        D_recv = {
            "calc_out": cache_entry_by_worker[[name[0] for name in self.sim_specs["out"]]],
            "libE_info": {
                "H_rows": cache_entry_by_worker["H_row"],
                "workerID": w,
            },
            "calc_status": CACHE_RETRIEVE,
            "calc_type": 1,
        }
        return D_recv

    def _handle_msg_from_worker(self, persis_info: dict, w: int, process_cache: bool = False) -> None:
        """Handles a message from worker w.

        If processing from the cache, create a simulated worker message containing
        the cache entry.
        """
        try:
            if process_cache:
                D_recv = self._create_simulated_D_recv(w)
                enum_desc, calc_id = Worker._extract_debug_data(1, D_recv)
            else:
                msg = self.wcomms[w].recv()
                tag, D_recv = msg
        except CommFinishedException:
            logger.debug(f"Finalizing message from Worker {w}")
            return
        if isinstance(D_recv, WorkerErrMsg):
            self.W[w]["active"] = 0
            logger.debug(f"Manager received exception from worker {w}")
            if not self.WorkerExc:
                self.WorkerExc = True
                self._kill_workers()
                raise WorkerException(f"Received error message from worker {w}", D_recv.msg, D_recv.exc)
        elif isinstance(D_recv, logging.LogRecord):
            logger.vdebug(f"Manager received a log message from worker {w}")  # type: ignore[attr-defined]
            logging.getLogger(D_recv.name).handle(D_recv)
        else:
            if process_cache:
                logger.debug(f"Manager retrieved cached message redirected from worker {w}")
                calc_msg = f"""{enum_desc} {calc_id}: {"sim"} {self.cache_timer}"""
                calc_msg += f" Status: {calc_status_strings[CACHE_RETRIEVE]}"
                logging.getLogger(LogConfig.config.stats_name).info(calc_msg)  # libE_stats
                self.hist.update_history_f(D_recv, self.kill_canceled_sims)
                outstanding = self.hist.H["sim_started"] & ~self.hist.H["sim_ended"] & (self.hist.H["sim_worker"] == w)
                if not np.any(outstanding):
                    self.W[w]["active"] = 0
                    self._freeup_resources(w)
            else:
                logger.debug(f"Manager received data message from worker {w}")
                self._update_state_on_worker_msg(persis_info, D_recv, w)

    def _kill_cancelled_sims(self) -> None:
        """Send kill signals to any sims marked as cancel_requested"""

        if self.kill_canceled_sims and self.libE_specs.get("_gc_only"):
            H = self.hist.H
            for future, (rows, _, _) in self._gc_futures.items():
                if not future.done() and np.all(H["cancel_requested"][rows] & ~H["kill_sent"][rows]):
                    H["kill_sent"][rows] = True
                    GCSession.cancel(future)
        elif self.kill_canceled_sims:
            inds_to_check = np.arange(self.hist.last_ended + 1, self.hist.last_started + 1)

            kill_sim = (
                self.hist.H["sim_started"][inds_to_check]
                & self.hist.H["cancel_requested"][inds_to_check]
                & ~self.hist.H["sim_ended"][inds_to_check]
                & ~self.hist.H["kill_sent"][inds_to_check]
            )
            kill_sim_rows = inds_to_check[kill_sim]

            # Note that a return is still expected when running sims are killed
            if np.any(kill_sim):
                logger.debug(f"Manager sending kill signals to H indices {kill_sim_rows}")
                kill_ids = self.hist.H["sim_id"][kill_sim_rows]
                kill_on_workers = self.hist.H["sim_worker"][kill_sim_rows]

                for w in kill_on_workers:
                    self.wcomms[w].send(STOP_TAG, MAN_SIGNAL_KILL)
                    self.hist.H["kill_sent"][kill_ids] = True

    # --- Handle termination

    def _final_receive_and_kill(self, persis_info: dict) -> tuple[dict, int, int]:
        """
        Tries to receive from any active workers.

        If time expires before all active workers have been received from, a
        nonblocking receive is posted (though the manager will not receive this
        data) and a kill signal is sent.
        """

        self._stop_persistent_workers(persis_info)

        exit_flag = 0
        while (any(self.W["active"]) or any(self.W["persis_state"])) and exit_flag == 0:
            persis_info = self._receive_from_workers_or_cache(persis_info)
            if self.term_test(logged=False) == 2:
                if not any(self.W["persis_state"]):
                    if any(self.W["active"]):
                        logger.manager_warning(_WALLCLOCK_MSG_ACTIVE)  # type: ignore
                    else:
                        logger.manager_warning(_WALLCLOCK_MSG_ALL_RETURNED)  # type: ignore
                    exit_flag = 2
            if self.WorkerExc:
                exit_flag = 1

        return self._finish_shutdown(persis_info, exit_flag)

    def _stop_persistent_workers(self, persis_info: dict) -> None:
        if any(self.W["persis_state"]):
            for w in self.W["worker_id"][self.W["persis_state"] > 0]:
                logger.debug(f"Manager sending PERSIS_STOP to worker {w}")
                if self.libE_specs.get("final_gen_send", False):
                    rows_to_send = np.where(self.hist.H["sim_ended"] & ~self.hist.H["gen_informed"])[0]
                    work = {
                        "H_fields": self.gen_specs["persis_in"],
                        "persis_info": persis_info.get(w),
                        "tag": PERSIS_STOP,
                        "libE_info": {"persistent": True, "H_rows": rows_to_send},
                    }
                    self._check_work_order(work, w, force=True)
                    self._send_work_order(work, w)
                    self.hist.update_history_to_gen(rows_to_send)
                else:
                    self.wcomms[w].send(PERSIS_STOP, MAN_SIGNAL_KILL)
                if not self.W[w]["active"]:
                    # Re-activate if necessary
                    self.W[w]["active"] = self.W[w]["persis_state"]
                self.persis_pending.append(w)

    def _finish_shutdown(self, persis_info: dict, exit_flag: int) -> tuple[dict, int, int]:
        self._init_every_k_save(complete=self.libE_specs["save_H_on_completion"])
        self._kill_workers()
        self._clean_up_thread()

        if self.live_data is not None:
            self.live_data.finalize(self.hist)

        persis_info["num_gens_started"] = 0
        return persis_info, exit_flag, self.elapsed()

    def _sim_max_given(self) -> bool:
        if "sim_max" in self.exit_criteria:
            return self.hist.sim_started_count >= self.exit_criteria["sim_max"] + self.hist.sim_started_offset
        else:
            return False

    def _get_alloc_libE_info(self) -> dict:
        """Selected statistics useful for alloc_f"""

        cache = self.hist.get_shelved_sims() if self.hist.cache_set else []

        return {
            "any_idle_workers": any(self.W["active"] == 0),
            "exit_criteria": self.exit_criteria,
            "elapsed_time": self.elapsed(),
            "gen_informed_count": self.hist.gen_informed_count,
            "manager_kill_canceled_sims": self.kill_canceled_sims,
            "scheduler_opts": self.scheduler_opts,
            "sim_started_count": self.hist.sim_started_count,
            "sim_ended_count": self.hist.sim_ended_count,
            "sim_max_given": self._sim_max_given(),
            "use_resource_sets": self.use_resource_sets,
            "gen_num_procs": self.gen_num_procs,
            "gen_num_gpus": self.gen_num_gpus,
            "gen_on_worker": self.libE_specs.get("gen_on_worker", False),
            "cache": cache,
            "hist": self.hist,
        }

    def _alloc_work(self, H: npt.NDArray, persis_info: dict) -> dict:
        """
        Calls work allocation function from alloc_specs. Copies protected libE
        fields before the alloc_f call and ensures they weren't modified
        """
        if self.safe_mode:
            saveH = repack_fields(H[protected_libE_fields], recurse=True)

        alloc_f = self.alloc_specs["alloc_f"]
        output = alloc_f(
            self.W,
            H,
            self.sim_specs,
            self.gen_specs,
            self.alloc_specs,
            persis_info,
            self._get_alloc_libE_info(),
        )

        if self.safe_mode:
            assert np.array_equal(saveH, H[protected_libE_fields]), "The allocation function modified protected fields"

        if len(output) == 2:
            output = output + ((0,))

        assert len(output) == 3, "alloc_f must return three outputs."
        assert isinstance(output[0], dict), "First alloc_f output must be a dictionary"
        assert isinstance(output[1], dict), "Second alloc_f output must be a dictionary"
        assert output[2] in [0, 1], "Third alloc_f output must be 0 or 1."

        return output

    def _init_gc(self) -> None:
        sim_f = self.sim_specs["sim_f"]
        self._gc_nparams = len(inspect.signature(sim_f).parameters)
        self._gc_executor, self._gc_fid = GCSession.get_or_create(self.sim_specs["globus_compute_endpoint"], sim_f)
        self._gc_futures: dict[concurrent.futures.Future, tuple[npt.NDArray, int, dict]] = {}
        self._gc_failed = False

    def _gc_cached_batch(self, rows: npt.NDArray, dtype: np.dtype) -> npt.NDArray | None:
        if not self.hist.cache_set or not dtype.names:
            return None

        cache = self.hist.get_shelved_sims()
        output_fields = [name for name, *_ in self.sim_specs["out"]]
        if not output_fields or not set((*dtype.names, *output_fields)).issubset(cache.dtype.names):
            return None

        matches = []
        for row in rows:
            match = self._find_cache_match(row, cache, dtype)
            if match < 0:
                return None
            matches.append(match)
        return cache[output_fields][matches]

    def _gc_submit(self, work: dict, w: int, persis_info: dict) -> None:
        info = work["libE_info"]
        if w == 0 or info.get("persistent") or info.get("active_recv"):
            raise ValueError("Globus Compute requires non-persistent simulations on virtual workers")

        rows = np.atleast_1d(np.asarray(info["H_rows"], dtype=int))
        if not len(rows):
            raise ValueError("Globus Compute simulation work orders must contain history rows")
        if "sim_max" in self.exit_criteria:
            remaining = self.exit_criteria["sim_max"] + self.hist.sim_started_offset - self.hist.sim_started_count
            rows = rows[:remaining]

        calc_in = repack_fields(self.hist.H[work["H_fields"]][rows]) if work["H_fields"] else np.empty(len(rows), [])
        libE_info = dict(info, H_rows=rows, comm=None, workerID=w)
        libE_info.pop("executor", None)
        p_info = work.get("persis_info") or {}
        args = (calc_in, p_info, self.sim_specs, libE_info)[: self._gc_nparams]
        self._update_state_on_alloc({**work, "libE_info": libE_info}, w)
        cached = self._gc_cached_batch(rows, calc_in.dtype)
        if cached is not None:
            logger.debug("Globus Compute cache hit for history rows %s", rows)
            self._gc_record_result(persis_info, rows, w, cached, {}, CACHE_RETRIEVE)
            return
        try:
            future = self._gc_executor.submit_to_registered_function(self._gc_fid, args=args)
        except Exception as exc:
            self._gc_record_failure(persis_info, rows, w, exc)
        else:
            self._gc_futures[future] = (rows, w, p_info)

    @staticmethod
    def _normalize_gc_result(result, p_info):
        if isinstance(result, (tuple, list)):
            if len(result) == 3:
                return tuple(result)
            if len(result) == 2:
                if isinstance(result[1], (int, str, np.integer)):
                    return result[0], p_info, result[1]
                return result[0], result[1], WORKER_DONE
            if len(result) == 1:
                return result[0], p_info, WORKER_DONE
            raise ValueError("Expected a simulation result or a tuple of up to three items")
        return result, p_info, WORKER_DONE

    def _gc_record_result(self, persis_info, rows, w, out, p_info, status):
        self.hist.H["sim_status"][rows] = status
        if status in (TASK_FAILED, TASK_FAILED_TO_START):
            self._gc_failed = True
            out = None
        self._update_state_on_worker_msg(
            persis_info,
            {
                "calc_type": EVAL_SIM_TAG,
                "calc_status": status,
                "calc_out": out,
                "libE_info": {
                    "H_rows": rows,
                    "cache_result": status == WORKER_DONE
                    and bool(self.sim_specs["out"])
                    and out is not None
                    and all(name in out.dtype.names for name, *_ in self.sim_specs["out"]),
                },
                "persis_info": p_info,
            },
            w,
        )

    def _gc_record_failure(self, persis_info, rows, w, exc):
        logger.error("Globus Compute task failed for history rows %s: %s", rows, exc)
        self._gc_record_result(persis_info, rows, w, None, {}, TASK_FAILED)

    def _gc_collect_futures(self, persis_info):
        for future in [f for f in self._gc_futures if f.done()]:
            rows, w, p_info = self._gc_futures.pop(future)
            if future.cancelled():
                status = MAN_SIGNAL_KILL if self.hist.H["kill_sent"][rows].all() else TASK_FAILED
                self._gc_record_result(persis_info, rows, w, None, {}, status)
                continue
            try:
                out, p_info, status = self._normalize_gc_result(future.result(), p_info)
                if out is not None and (
                    not isinstance(out, np.ndarray) or out.dtype.names is None or out.shape != rows.shape
                ):
                    raise ValueError("Expected one structured-array result row per input row")
                if p_info is not None and not isinstance(p_info, dict):
                    raise TypeError("Expected simulator persis_info to be a dictionary or None")
                if not isinstance(status, (int, str, np.integer)) or status in (
                    FINISHED_PERSISTENT_GEN_TAG,
                    FINISHED_PERSISTENT_SIM_TAG,
                ):
                    raise ValueError("Invalid status from a non-persistent Globus Compute simulator")
            except Exception as exc:
                self._gc_record_failure(persis_info, rows, w, exc)
            else:
                self._gc_record_result(persis_info, rows, w, out, p_info, status)

    def _run_gc_only(self, persis_info: dict) -> tuple[dict, int, int]:
        aborting = True
        try:
            while not self.term_test():
                self._kill_cancelled_sims()
                self._gc_collect_futures(persis_info)
                while self.wcomms[0].mail_flag():
                    self._handle_msg_from_worker(persis_info, 0)
                self._init_every_k_save()

                if self.term_test():
                    break
                work, persis_info, flag = self._alloc_work(self.hist.trim_H(), persis_info)
                if flag:
                    break

                for w, order in work.items():
                    if self._sim_max_given():
                        break
                    self._check_work_order(order, w)
                    if order["tag"] == EVAL_GEN_TAG:
                        if w != 0:
                            raise ValueError("Globus Compute generators must run on worker 0")
                        self._send_work_order(order, w)
                        self._update_state_on_alloc(order, w)
                    elif order["tag"] == EVAL_SIM_TAG:
                        self._gc_submit(order, w, persis_info)
                    else:
                        raise ValueError(f"Unsupported Globus Compute work order tag: {order['tag']}")

                if not (work or self.term_test(logged=False) or self.W["active"].any()):
                    raise AssertionError("alloc_f did not return any work, although all workers are idle.")
                time.sleep(0.001)
            aborting = False
        except WorkerException as exc:
            report_worker_exc(exc)
            raise LoggedException(exc.args[0], exc.args[1]) from None
        finally:
            result = self._gc_final_receive_and_kill(persis_info, aborting)
            self.wcomms = []
            sys.stdout.flush()
            sys.stderr.flush()
        return result

    def _gc_final_receive_and_kill(self, persis_info: dict, aborting: bool) -> tuple[dict, int, int]:
        timeout = self.libE_specs["worker_timeout"]
        deadline = None if timeout is None else time.monotonic() + timeout
        wallclock_max = self.exit_criteria.get("wallclock_max")
        while True:
            self._gc_collect_futures(persis_info)
            wallclock_expired = wallclock_max is not None and self.term_test_wallclock(wallclock_max)
            if (
                aborting
                or wallclock_expired
                or not self._gc_futures
                or (deadline is not None and time.monotonic() >= deadline)
            ):
                break
            time.sleep(0.001)

        timed_out = bool(self._gc_futures) or wallclock_expired
        for future, (rows, w, _) in list(self._gc_futures.items()):
            if future.done():
                continue
            self.hist.H["kill_sent"][rows] = True
            if GCSession.cancel(future) or future.done():
                continue
            self.hist.H["sim_status"][rows] = WORKER_KILL_ON_TIMEOUT
            self.W[w]["active"] = 0
            logger.warning("Stopped waiting for Globus Compute history rows %s; remote work may still finish", rows)
            del self._gc_futures[future]
        self._gc_collect_futures(persis_info)

        exit_flag = 2 if timed_out else int(self._gc_failed)
        try:
            if not self.WorkerExc:
                while self.wcomms[0].mail_flag():
                    self._handle_msg_from_worker(persis_info, 0)
                self._stop_persistent_workers(persis_info)
                while self.persis_pending:
                    if self.wcomms[0].mail_flag():
                        self._handle_msg_from_worker(persis_info, 0)
                    else:
                        time.sleep(0.001)
        finally:
            self.hist.save_cache()
            result = self._finish_shutdown(persis_info, exit_flag)
        return result

    # --- Main loop

    def run(self, persis_info: dict) -> tuple[dict, int, int]:
        """Runs the manager"""
        logger.debug(f"Manager initiated on node {socket.gethostname()}")
        logger.info(f"Manager exit_criteria: {self.exit_criteria}")

        if self.libE_specs.get("_gc_only"):
            return self._run_gc_only(persis_info)

        # Continue receiving and giving until termination test is satisfied
        try:
            while not self.term_test():
                self._kill_cancelled_sims()
                persis_info = self._receive_from_workers_or_cache(persis_info)
                Work, persis_info, flag = self._alloc_work(self.hist.trim_H(), persis_info)
                if flag:
                    break

                for w in Work:
                    if self._sim_max_given():
                        break
                    self._check_work_order(Work[w], w)
                    self._send_work_order(Work[w], w)
                    self._update_state_on_alloc(Work[w], w)
                if not (self.term_test() or any(self.W["active"] != 0)):
                    if self.libE_specs.get("service_mode"):
                        # Service mode: external producer may have nothing
                        # to dispatch right now. Throttle and re-poll instead
                        # of asserting (which would treat this as deadlock).
                        idle_timeout = self.libE_specs.get("service_mode_idle_timeout")
                        if idle_timeout is not None:
                            if self._service_idle_start is None:
                                self._service_idle_start = time.time()
                            elif time.time() - self._service_idle_start > idle_timeout:
                                logger.info(f"service_mode idle for {idle_timeout}s with no work, exiting")
                                break
                        time.sleep(0.1)
                        continue
                    raise AssertionError("alloc_f did not return any work, although all workers are idle.")
                # work was dispatched OR workers active OR terminating — reset idle clock
                self._service_idle_start = None
        except WorkerException as e:
            report_worker_exc(e)
            raise LoggedException(e.args[0], e.args[1]) from None
        except Exception as e:
            logger.error(traceback.format_exc())
            raise LoggedException(e.args) from None
        finally:
            self.hist.save_cache()
            # Return persis_info, exit_flag, elapsed time
            result = self._final_receive_and_kill(persis_info)
            self.wcomms = []
            sys.stdout.flush()
            sys.stderr.flush()
        return result
