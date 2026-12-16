import copy
import warnings
from math import gamma, pi, sqrt
from typing import Any

import numpy as np
from gest_api.vocs import VOCS
from numpy import typing as npt

from libensemble.generators import LibensembleGenerator
from libensemble.message_numbers import EVAL_GEN_TAG, FINISHED_PERSISTENT_GEN_TAG, PERSIS_STOP
from libensemble.utils.misc import map_numpy_array, np_to_list_dicts, unmap_numpy_array


class APOSMM(LibensembleGenerator):
    """
    APOSMM coordinates multiple local optimization runs, dramatically reducing time for
    discovering multiple minima on parallel systems.

    This *generator* adheres to the `Generator Standard <https://github.com/campa-consortium/generator_standard>`_.

    .. seealso::

        `https://doi.org/10.1007/s12532-017-0131-4 <https://doi.org/10.1007/s12532-017-0131-4>`_

    APOSMM uses normalized coordinates internally; users only need to define the physical-domain variables. E.g.,:

    .. code-block:: python

        vars_std = {
            "var1": [-10.0, 10.0],
            "var2": [0.0, 100.0],
            "var3": [1.0, 50.0],
        }
        variables_mapping = {
            "x": ["var1", "var2", "var3"],
        }
        gen = APOSMM(vocs, 3, 3, variables_mapping=variables_mapping, ...)

    Getting started
    ---------------

    APOSMM requires a minimal sample before starting optimization. A random sample across the domain
    can either be retrieved via a ``suggest()`` call right after initialization, or the user can ingest
    a set of sample points via ``ingest()``. The minimal sample size is specified via the ``initial_sample_size``
    parameter. This many evaluated sample points *must* be provided to APOSMM before it will provide any
    local optimization points.

    .. code-block:: python

        # Approach 1: Retrieve sample points via suggest()
        gen = APOSMM(vocs, max_active_runs=2, initial_sample_size=10)

        # ask APOSMM for some sample points
        initial_sample = gen.suggest(10)
        for point in initial_sample:
            point["f"] = func(point["x"])
        gen.ingest(initial_sample)

        # APOSMM will now provide local-optimization points.
        points = gen.suggest(10)

        # ----------------

        # Approach 2: Ingest pre-computed sample points via ingest()
        gen = APOSMM(vocs, max_active_runs=2, initial_sample_size=10)

        initial_sample = create_initial_sample()
        for point in initial_sample:
            point["f"] = func(point["x"])

        # provide APOSMM with sample points
        gen.ingest(initial_sample)

        # APOSMM will now provide local-optimization points.
        points = gen.suggest(10)

        ...


    .. important::
        After the initial sample phase, APOSMM cannot accept additional "arbitrary"
        sample points that are not associated with local optimization runs.


    .. code-block:: python

        gen = APOSMM(vocs, max_active_runs=2, initial_sample_size=10)

        # ask APOSMM for some sample points
        initial_sample = gen.suggest(10)
        for point in initial_sample:
            point["f"] = func(point["x"])
        gen.ingest(initial_sample)

        # APOSMM will now provide local-optimization points.
        points_from_aposmm = gen.suggest(10)
        for point in points_from_aposmm:
            point["f"] = func(point["x"])
        gen.ingest(points_from_aposmm)

        gen.ingest(another_sample)  # THIS CRASHES

    Parameters
    ----------
    vocs: ``VOCS``
        The VOCS object, adhering to the VOCS interface from the Generator Standard.

    max_active_runs: ``int``
        Bound on number of runs APOSMM is *concurrently* advancing.

    initial_sample_size: ``int``

        Minimal sample points required before starting optimization.

        If ``suggest(N)`` is called first, APOSMM produces this many random sample points across the domain,
        with ``N <= initial_sample_size``.

        If ``ingest(sample)`` is called first, multiple calls like ``ingest(sample)`` are required until
        the total number of points ingested is ``>= initial_sample_size``.

    History: ``npt.NDArray`` = ``[]``
        An optional history of previously evaluated points.

    sample_points: ``npt.NDArray`` = ``None``
        Included for compatibility with the underlying algorithm.
        Points to be sampled (original domain).
        If more sample points are needed by APOSMM during the course of the
        optimization, points will be drawn uniformly over the domain.

    localopt_method: ``str`` = "scipy_Nelder-Mead" (scipy) or "LN_BOBYQA" (nlopt)
        The local optimization method to use. Others being added over time.

    mu: ``float`` = ``1e-8``
        Distance from the boundary that all localopt starting points must satisfy

    nu: ``float`` = ``1e-8``
        Distance from identified minima that all starting points must satisfy

    rk_const: ``float`` = ``None``
        Multiplier in front of the ``r_k`` value.
        If not provided, it will be set to ``0.5 * ((gamma(1 + (n / 2)) * 5) ** (1 / n)) / sqrt(pi)``

    xtol_abs: ``float`` = ``1e-6``
        Localopt method's convergence tolerance.

    ftol_abs: ``float`` = ``1e-6``
        Localopt method's convergence tolerance.

    opt_return_codes: ``list[int]`` = ``[0]``
        scipy only: List of return codes that determine if a point should be ruled a local minimum.

    dist_to_bound_multiple: ``float`` = ``0.5``
        What fraction of the distance to the nearest boundary should the initial
        step size be in localopt runs.

    random_seed: ``int`` = ``1``
        Seed for the random number generator.
    """

    returns_id = True
    internal_fields = ["x_on_cube"]

    def _validate_vocs(self, vocs: VOCS):
        if len(vocs.constraints):
            warnings.warn("APOSMM does not support constraints in VOCS. Ignoring.")
        if len(vocs.constants):
            warnings.warn("APOSMM does not support constants in VOCS. Ignoring.")

    def __init__(
        self,
        vocs: VOCS,
        max_active_runs: int,
        initial_sample_size: int,
        History: npt.NDArray = [],
        sample_points: npt.NDArray | None = None,
        localopt_method: str = "scipy_Nelder-Mead",
        rk_const: float | None = None,
        xtol_abs: float = 1e-6,
        ftol_abs: float = 1e-6,
        opt_return_codes: list[int] = [0],
        mu: float = 1e-8,
        nu: float = 1e-8,
        dist_to_bound_multiple: float = 0.05,
        random_seed: int = 1,
        **kwargs,
    ) -> None:

        from libensemble.gen_funcs.aposmm_localopt_support import LocalOptInterfacer
        from libensemble.gen_funcs.persistent_aposmm import (
            add_k_sample_points_to_local_H,
            add_to_local_H,
            clean_up_and_stop,
            decide_where_to_start_localopt,
            initialize_APOSMM,
            initialize_children,
            initialize_dists_and_inds,
            update_history_dist,
            update_history_optimal,
        )

        self._add_k_sample_points = add_k_sample_points_to_local_H
        self._add_to_local_H = add_to_local_H
        self._clean_up_and_stop = clean_up_and_stop
        self._decide_where_to_start = decide_where_to_start_localopt
        self._initialize_dists_and_inds = initialize_dists_and_inds
        self._update_history_dist = update_history_dist
        self._update_history_optimal = update_history_optimal
        self._LocalOptInterfacer = LocalOptInterfacer

        self.vocs = vocs

        variables_mapping = kwargs.get("variables_mapping", {})
        self._internal_vocs_fields = list(variables_mapping.get("x_on_cube", []))

        gen_specs: dict[str, Any] = {"user": {}}
        persis_info: dict[str, Any] = {}
        FIELDS = [
            "initial_sample_size",
            "sample_points",
            "localopt_method",
            "rk_const",
            "xtol_abs",
            "ftol_abs",
            "mu",
            "nu",
            "opt_return_codes",
            "dist_to_bound_multiple",
            "max_active_runs",
            "random_seed",
        ]

        for k in FIELDS:
            val = locals().get(k)
            if val is not None:
                gen_specs["user"][k] = val

        super().__init__(vocs, History, persis_info, gen_specs, {}, **kwargs)
        self.variables_mapping.pop("x_on_cube", None)

        x_mapping = self.variables_mapping.get("x", [])
        if not x_mapping:
            raise ValueError("APOSMM requires at least one variable mapped to 'x'.")
        try:
            self.gen_specs["user"]["lb"] = np.array([vocs.variables[var].domain[0] for var in x_mapping])
            self.gen_specs["user"]["ub"] = np.array([vocs.variables[var].domain[1] for var in x_mapping])
        except KeyError as exc:
            raise ValueError(f"Mapped APOSMM variable {exc.args[0]!r} is not present in VOCS.") from exc
        x_size = len(x_mapping)
        if not rk_const:
            rk_const = 0.5 * ((gamma(1 + (x_size / 2)) * 5) ** (1 / x_size)) / sqrt(pi)
            self.gen_specs["user"]["rk_const"] = rk_const
        self.internal_fields = ["x_on_cube", *self._internal_vocs_fields]
        gen_specs["out"] = [
            ("x", float, x_size),
            ("x_on_cube", float, x_size),
            ("sim_id", int),
            ("local_min", bool),
            ("local_pt", bool),
        ]

        gen_specs["persis_in"] = ["sim_id", "x", "x_on_cube", "f", "sim_ended"]
        if "components" in kwargs or "components" in gen_specs.get("user", {}):
            gen_specs["persis_in"].append("fvec")

        # Initialize APOSMM internal state directly (in-process, no QCommProcess wrapper)
        user_specs = gen_specs["user"]
        libE_info: dict[str, Any] = {"comm": []}
        init_H = self._add_internal_coordinates(History) if len(History) else History
        self._n, self._n_s, self._rk_const, self._ld, self._mu, self._nu, _, self.local_H = initialize_APOSMM(
            init_H, user_specs, libE_info
        )
        (
            self._local_opters,
            self._sim_id_to_child_inds,
            self._run_order,
            self._run_pts,
            self._total_runs,
            self._ended_runs,
            self._fields_to_pass,
        ) = initialize_children(user_specs)

        self._user_specs = user_specs
        self._max_active_runs = max_active_runs
        self._rng = np.random.default_rng(random_seed)

        self.all_local_minima: list[npt.NDArray] = []
        self._told_initial_sample = int(self._n_s) >= int(user_specs["initial_sample_size"])
        self._first_called_method: str | None = None
        self._initial_sample_generated = False
        self._initial_suggest_idx = 0
        self._suggest_buf: list[int] = []
        self._pending_results: list[npt.NDArray] = []
        self._first_pass = True
        self._stopped = False
        self.gen_result: tuple[npt.NDArray | list | None, dict | None, int | None] | None = None

    def _cleanup_local_opters(self) -> None:
        """Terminate all running local optimizer child processes."""
        if self._local_opters:
            self._clean_up_and_stop(self._local_opters)
            self._local_opters.clear()

    def _add_internal_coordinates(self, results: npt.NDArray) -> npt.NDArray:
        if results is None or not len(results):
            return results

        pending_mapping = {k: v for k, v in self.variables_mapping.items() if k not in results.dtype.names}
        if pending_mapping:
            results = map_numpy_array(results, pending_mapping)
        if "x" not in results.dtype.names:
            raise ValueError("APOSMM ingest data must include the 'x' variable.")

        internal_fields = [name for name in self._internal_vocs_fields if name in results.dtype.names]
        if internal_fields:
            dtype = [(name, results.dtype[name]) for name in results.dtype.names if name not in internal_fields]
            public_results = np.zeros(len(results), dtype=dtype)
            for name in public_results.dtype.names:
                public_results[name] = results[name]
            results = public_results

        if "x_on_cube" not in results.dtype.names:
            dtype = list(results.dtype.descr) + [("x_on_cube", float, (len(self.gen_specs["user"]["lb"]),))]
            converted = np.zeros(len(results), dtype=dtype)
            for name in results.dtype.names:
                converted[name] = results[name]
            results = converted

        lb = self.gen_specs["user"]["lb"]
        ub = self.gen_specs["user"]["ub"]
        x_vals = np.asarray(results["x"], dtype=float)
        if x_vals.ndim == 1 and len(lb) == 1:
            x_vals = x_vals[:, np.newaxis]
        x_on_cube = (x_vals - lb) / (ub - lb)
        if self.gen_specs["user"].get("periodic"):
            x_on_cube %= 1
        results["x_on_cube"] = x_on_cube if results["x_on_cube"].ndim == 2 else x_on_cube.reshape(-1)
        return results

    def _remove_internal_coordinates(self, results: npt.NDArray) -> npt.NDArray:
        if results is None:
            return results
        internal_fields = {"x_on_cube", *self._internal_vocs_fields}
        fields_to_remove = internal_fields.intersection(results.dtype.names)
        if not fields_to_remove:
            return results
        dtype = [(name, results.dtype[name]) for name in results.dtype.names if name not in fields_to_remove]
        public_results = np.zeros(len(results), dtype=dtype)
        for name in public_results.dtype.names:
            public_results[name] = results[name]
        return public_results

    def _slot_in_data(self, results: npt.NDArray) -> None:
        """Slot ingested results into local_H during the initial sample phase."""
        n_new = len(results)
        if n_new == 0:
            return

        has_valid_sim_ids = (
            self._initial_sample_generated
            and "sim_id" in results.dtype.names
            and np.all((results["sim_id"] >= 0) & (results["sim_id"] < len(self.local_H)))
        )

        if has_valid_sim_ids:
            for row in results:
                idx = int(row["sim_id"])
                for name in results.dtype.names:
                    if name == "sim_id":
                        continue
                    if name in self.local_H.dtype.names:
                        self.local_H[name][idx] = row[name]
                self.local_H["sim_ended"][idx] = True
        elif self._initial_sample_generated:
            pending_inds = np.where(~self.local_H["sim_ended"])[0]
            if len(pending_inds) < n_new:
                extra = n_new - len(pending_inds)
                old_len = len(self.local_H)
                self.local_H.resize(old_len + extra, refcheck=False)
                self._initialize_dists_and_inds(self.local_H, extra)
                self.local_H["sim_id"][old_len:] = np.arange(old_len, old_len + extra)
                pending_inds = np.concatenate([pending_inds, np.arange(old_len, old_len + extra)])
            target_inds = pending_inds[:n_new]
            for row, idx in zip(results, target_inds):
                for name in results.dtype.names:
                    if name == "sim_id":
                        continue
                    if name in self.local_H.dtype.names:
                        self.local_H[name][idx] = row[name]
                self.local_H["sim_ended"][idx] = True
        else:
            start_idx = len(self.local_H)
            self.local_H.resize(start_idx + n_new, refcheck=False)
            self._initialize_dists_and_inds(self.local_H, n_new)
            self.local_H["sim_id"][start_idx : start_idx + n_new] = np.arange(start_idx, start_idx + n_new)
            for name in results.dtype.names:
                if name == "sim_id":
                    continue
                if name in self.local_H.dtype.names:
                    self.local_H[name][start_idx : start_idx + n_new] = results[name]
            self.local_H["sim_ended"][start_idx : start_idx + n_new] = True

        self._n_s = int(np.sum(self.local_H["sim_ended"] & ~self.local_H["local_pt"]))
        self._update_history_dist(self.local_H, self._n)

    def _empty_public_out(self) -> npt.NDArray:
        out_fields = [i[0] for i in self.gen_specs["out"]]
        empty = np.zeros(0, dtype=[(name, self.local_H.dtype[name]) for name in out_fields])
        return self._remove_internal_coordinates(empty)

    def _apply_pending_results(self, pending_batches: list[npt.NDArray]) -> int:
        """Apply pending ingested result batches into local_H and return total row count."""
        n_r = 0
        for calc_in in pending_batches:
            for name in ["f", "x_on_cube", "grad", "fvec"]:
                if name in self._fields_to_pass:
                    assert name in calc_in.dtype.names, (
                        name
                        + " must be returned to persistent_aposmm for localopt_method: "
                        + self._user_specs["localopt_method"]
                    )
            if "sim_id" not in calc_in.dtype.names:
                raise ValueError("APOSMM ingest data after initial sample must include 'sim_id' or '_id'.")
            for row in calc_in:
                sim_id = int(row["sim_id"])
                if sim_id < 0 or sim_id >= len(self.local_H):
                    raise IndexError(f"Unknown sim_id {sim_id} ingested after initial sample phase.")
                self.local_H["sim_ended"][sim_id] = True
                for name in calc_in.dtype.names:
                    if name in self.local_H.dtype.names:
                        self.local_H[name][sim_id] = row[name]
            n_r += len(calc_in)

        self._n_s = int(np.sum(self.local_H["sim_ended"] & ~self.local_H["local_pt"]))
        self._update_history_dist(self.local_H, self._n)
        return n_r

    def _step_aposmm(self) -> None:
        """Advance local optimizers with pending results, start new runs, and queue next points."""
        from libensemble.gen_funcs.aposmm_localopt_support import ConvergedMsg

        new_opt_inds: list[int] = []
        new_inds: list[int] = []
        n_r = 0

        if self._pending_results:
            pending_batches = self._pending_results
            self._pending_results = []
            n_r = self._apply_pending_results(pending_batches)

            if np.sum(self.local_H["local_min"]) >= self._user_specs.get("stop_after_k_minima", np.inf) or len(
                self._ended_runs
            ) >= self._user_specs.get("stop_after_k_runs", np.inf):
                self._cleanup_local_opters()
                self._stopped = True
                return

            for calc_in in pending_batches:
                for row in calc_in:
                    sim_id = int(row["sim_id"])
                    if self._sim_id_to_child_inds.get(sim_id):
                        for child_idx in self._sim_id_to_child_inds[sim_id]:
                            if child_idx not in self._local_opters:
                                continue
                            x_new = self._local_opters[child_idx].iterate(row[self._fields_to_pass])
                            if isinstance(x_new, ConvergedMsg):
                                x_opt = x_new.x
                                opt_flag = x_new.opt_flag
                                opt_ind = self._update_history_optimal(
                                    x_opt,
                                    opt_flag,
                                    self.local_H,
                                    self._run_order[child_idx],
                                )
                                new_opt_inds.append(opt_ind)
                                self._local_opters.pop(child_idx)
                                self._ended_runs.append(child_idx)
                            else:
                                self._add_to_local_H(self.local_H, x_new, self._user_specs, local_flag=1, on_cube=True)
                                new_inds.append(len(self.local_H) - 1)
                                sid = int(self.local_H[-1]["sim_id"])
                                self._run_order[child_idx].append(sid)
                                self._run_pts[child_idx].append(x_new)
                                if sid in self._sim_id_to_child_inds:
                                    self._sim_id_to_child_inds[sid] += (child_idx,)
                                else:
                                    self._sim_id_to_child_inds[sid] = (child_idx,)

        starting_inds = self._decide_where_to_start(
            self.local_H,
            self._n,
            self._n_s,
            self._rk_const,
            self._ld,
            self._mu,
            self._nu,
        )

        for ind in starting_inds:
            if len([p for p in self._local_opters.values() if p.is_running]) < self._max_active_runs:
                self.local_H["started_run"][ind] = 1
                local_opter = self._LocalOptInterfacer(
                    self._user_specs,
                    self.local_H[ind]["x_on_cube"],
                    self.local_H[ind]["f"] if "f" in self._fields_to_pass else self.local_H[ind]["fvec"],
                    self.local_H[ind]["grad"] if "grad" in self._fields_to_pass else None,
                )
                self._local_opters[self._total_runs] = local_opter
                x_new = local_opter.iterate(self.local_H[ind][self._fields_to_pass])
                self._add_to_local_H(self.local_H, x_new, self._user_specs, local_flag=1, on_cube=True)
                new_inds.append(len(self.local_H) - 1)
                sid = int(self.local_H[-1]["sim_id"])
                self._run_order[self._total_runs] = [ind, sid]
                self._run_pts[self._total_runs] = [self.local_H[ind]["x_on_cube"], x_new]
                if sid in self._sim_id_to_child_inds:
                    self._sim_id_to_child_inds[sid] += (self._total_runs,)
                else:
                    self._sim_id_to_child_inds[sid] = (self._total_runs,)
                self._total_runs += 1

        if self._first_pass:
            num_samples = self._max_active_runs - 1 - len(new_inds)
            self._first_pass = False
        else:
            num_samples = n_r - len(new_inds)

        if num_samples > 0:
            self._add_k_sample_points(
                num_samples,
                self._user_specs,
                self.persis_info,
                self._n,
                [],
                self.local_H,
                self._sim_id_to_child_inds,
                self._rng,
            )
            new_inds.extend(range(len(self.local_H) - num_samples, len(self.local_H)))

        if new_opt_inds:
            out_fields = [i[0] for i in self.gen_specs["out"]]
            opt_rows = self.local_H[new_opt_inds][out_fields].copy()
            min_idxs = opt_rows["local_min"]
            if min_idxs.any():
                self.all_local_minima.append(opt_rows[min_idxs])

        self._suggest_buf.extend(new_inds)

    def suggest_numpy(self, num_points: int | None = 0) -> npt.NDArray:
        """Request the next set of points to evaluate, as a NumPy array."""
        out_fields = [i[0] for i in self.gen_specs["out"]]
        num_points = num_points or 0

        if self._first_called_method is None:
            self._first_called_method = "suggest"

        if not self._told_initial_sample:
            total = int(self._user_specs["initial_sample_size"])
            if not self._initial_sample_generated:
                self._add_k_sample_points(
                    total,
                    self._user_specs,
                    self.persis_info,
                    self._n,
                    [],
                    self.local_H,
                    self._sim_id_to_child_inds,
                    self._rng,
                )
                self._initial_sample_generated = True
                self._initial_suggest_idx = len(self.local_H) - total
                self._initial_sample_end = len(self.local_H)

            if self._initial_suggest_idx >= self._initial_sample_end:
                raise RuntimeError("Cannot suggest points since APOSMM is currently expecting to receive a sample")

            k = num_points if num_points > 0 else (self._initial_sample_end - self._initial_suggest_idx)
            start = self._initial_suggest_idx
            end = min(start + k, self._initial_sample_end)
            result = self.local_H[start:end][out_fields].copy()
            self._initial_suggest_idx = end
            return self._remove_internal_coordinates(result)

        if self._stopped:
            return self._empty_public_out()

        if self._first_pass or self._pending_results:
            try:
                self._step_aposmm()
            except Exception:
                self._cleanup_local_opters()
                raise

        if self._stopped:
            return self._empty_public_out()

        if not self._suggest_buf:
            raise RuntimeError("Cannot suggest points since APOSMM is currently expecting to receive a sample")

        if num_points > 0:
            inds = self._suggest_buf[:num_points]
            self._suggest_buf = self._suggest_buf[num_points:]
        else:
            inds = self._suggest_buf
            self._suggest_buf = []

        result = self.local_H[inds][out_fields].copy()
        return self._remove_internal_coordinates(result)

    def ingest_numpy(self, results: npt.NDArray, tag: int = EVAL_GEN_TAG) -> None:
        """Send the results of evaluations to the generator."""
        if results is None:
            if tag == PERSIS_STOP:
                self.finalize()
            return

        if self._first_called_method is None:
            self._first_called_method = "ingest"

        if len(results) == 0:
            return

        results = self._add_internal_coordinates(results)

        if not self._told_initial_sample:
            self._slot_in_data(results)
            if self._n_s >= int(self._user_specs["initial_sample_size"]):
                self._told_initial_sample = True
            return

        self._pending_results.append(results.copy())

    def suggest_updates(self) -> list[npt.NDArray]:
        """Request a list of NumPy arrays containing entries that have been identified as minima."""
        minima = copy.deepcopy(self.all_local_minima)
        self.all_local_minima = []
        return [self._remove_internal_coordinates(item) for item in minima]

    def setup(self) -> None:
        """Reject legacy setup calls; direct APOSMM initializes in its constructor."""
        raise RuntimeError("Direct APOSMM does not require setup().")

    def finalize(self) -> None:
        """Stop all local optimizer processes and store the final history."""
        if self._first_called_method is None:
            raise RuntimeError("Generator has not been started.")
        if self._pending_results:
            pending_batches = self._pending_results
            self._pending_results = []
            self._apply_pending_results(pending_batches)
        self._cleanup_local_opters()
        self.persis_info["run_order"] = self._run_order
        self.gen_result = (self.local_H, self.persis_info, FINISHED_PERSISTENT_GEN_TAG)

    def export(
        self, vocs_field_names: bool = False, as_dicts: bool = False
    ) -> tuple[npt.NDArray | list | None, dict | None, int | None]:
        """Return the APOSMM history, persistent information, and exit tag."""
        if self.gen_result is None:
            return (None, None, None)

        local_H, persis_info, tag = self.gen_result
        if vocs_field_names and local_H is not None and self.variables_mapping:
            local_H = unmap_numpy_array(local_H, self.variables_mapping)
        if as_dicts and local_H is not None:
            if vocs_field_names and self.variables_mapping:
                local_H = np_to_list_dicts(local_H, self.variables_mapping)
            else:
                local_H = np_to_list_dicts(local_H)
        return (local_H, persis_info, tag)
