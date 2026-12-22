import inspect
import logging
import logging.handlers
import time

import numpy.typing as npt

from libensemble.comms.comms import QCommThread
from libensemble.generators import LibensembleGenerator, PersistentGenInterfacer
from libensemble.message_numbers import EVAL_GEN_TAG, FINISHED_PERSISTENT_GEN_TAG, PERSIS_STOP, STOP_TAG
from libensemble.tools.persistent_support import PersistentSupport
from libensemble.utils.misc import list_dicts_to_np, map_numpy_array, np_to_list_dicts, unmap_numpy_array

logger = logging.getLogger(__name__)


class Runner:
    @classmethod
    def from_specs(cls, specs):
        if specs.get("threaded"):
            return ThreadRunner(specs)
        if (generator := specs.get("generator")) is not None:
            if isinstance(generator, PersistentGenInterfacer):
                return LibensembleGenThreadRunner(specs)
            if isinstance(generator, LibensembleGenerator):
                return LibensembleGenRunner(specs)
            else:
                return StandardGenRunner(specs)
        else:
            return Runner(specs)

    def __init__(self, specs):
        self.specs = specs
        self.f = specs.get("sim_f") or specs.get("gen_f")

    def _truncate_args(self, calc_in: npt.NDArray, persis_info, libE_info):
        nparams = len(inspect.signature(self.f).parameters)
        args = [calc_in, persis_info, self.specs, libE_info]
        return args[:nparams]

    def _result(self, calc_in: npt.NDArray, persis_info: dict, libE_info: dict) -> (npt.NDArray, dict, int | None):
        """User function called in-place"""
        args = self._truncate_args(calc_in, persis_info, libE_info)
        return self.f(*args)

    def shutdown(self) -> None:
        pass

    def run(self, calc_in: npt.NDArray, Work: dict) -> (npt.NDArray, dict, int | None):
        if Work["persis_info"] is None:
            Work["persis_info"] = {}
        out = self._result(calc_in, Work["persis_info"], Work["libE_info"])

        # Help users who mixed up sim_f and simulator parameters
        if isinstance(out, (tuple, list)):
            calc_out = out[0]
        else:
            calc_out = out

        if isinstance(calc_out, dict):
            raise AttributeError(
                "Manager received a dictionary from a simulation. "
                "Perhaps you meant to set `SimSpecs.simulator` instead of `SimSpecs.sim_f`?"
            )
        return out


class ThreadRunner(Runner):
    def __init__(self, specs):
        super().__init__(specs)
        self.thread_handle = None

    def _result(self, calc_in: npt.NDArray, persis_info: dict, libE_info: dict) -> (npt.NDArray, dict, int | None):
        args = self._truncate_args(calc_in, persis_info, libE_info)
        self.thread_handle = QCommThread(self.f, None, *args, user_function=True)
        self.thread_handle.run()
        return self.thread_handle.result()

    def shutdown(self) -> None:
        if self.thread_handle is not None:
            self.thread_handle.terminate()


class StandardGenRunner(Runner):
    """Interact with suggest/ingest generator. Base class initialized for third-party generators."""

    def __init__(self, specs):
        super().__init__(specs)
        self.gen = specs.get("generator")

    def _get_points_updates(self, batch_size: int) -> (npt.NDArray, npt.NDArray):
        # no suggest_updates on external gens
        return (
            list_dicts_to_np(
                self.gen.suggest(batch_size),
                dtype=self.specs.get("out"),
                mapping=getattr(self.gen, "variables_mapping", {}),
            ),
            None,
        )

    def _convert_ingest(self, x: npt.NDArray) -> list:
        self.gen.ingest(np_to_list_dicts(x))

    def _convert_initial_ingest(self, x: npt.NDArray) -> list:
        self.gen.ingest(np_to_list_dicts(x, mapping=getattr(self.gen, "variables_mapping", {})))

    def _loop_over_gen(self, tag, Work, H_in):
        """Interact with suggest/ingest generator that *does not* contain a background thread"""
        while tag not in [PERSIS_STOP, STOP_TAG]:
            batch_size = self.specs.get("batch_size") or len(H_in)
            H_out, updates = self._get_points_updates(batch_size)
            if updates:
                for u in updates:
                    self.ps.send(u, keep_state=True)
            if (H_out is None or len(H_out) == 0) and getattr(self.gen, "_stopped", False):
                return None
            tag, Work, H_in = self.ps.send_recv(H_out)
            if H_in is not None:
                self._convert_ingest(H_in)
        return H_in

    def _get_initial_suggest(self, libE_info) -> npt.NDArray:
        """Get initial batch from generator based on generator type"""
        initial_batch = self.specs.get("initial_batch_size") or self.specs.get("batch_size") or libE_info["batch_size"]
        H_out = self.gen.suggest(initial_batch)
        return H_out

    def _start_generator_loop(self, tag, Work, H_in):
        """Start the generator loop after choosing best way of giving initial results to gen"""
        if H_in is not None:
            self._convert_initial_ingest(H_in)
        return self._loop_over_gen(tag, Work, H_in)

    def _create_initial_sample(self, sample_method, num_points):
        """Create initial sample points using the specified sampling method.

        ``sample_method`` may be either a string naming a built-in sampler
        (instantiated here with the VOCS), or a pre-constructed sampler
        instance with a ``suggest()`` method (used directly).
        """
        from libensemble.gen_classes.sampling import LatinHypercubeSample, UniformSample

        if isinstance(sample_method, str):
            samplers = {
                "uniform": UniformSample,
                "latin_hypercube": LatinHypercubeSample,
            }
            if sample_method not in samplers:
                raise ValueError(
                    f"Unknown initial_sample_method: {sample_method!r}. " f"Supported: {list(samplers.keys())}"
                )
            sampler = samplers[sample_method](vocs=self.specs.get("vocs"))
        else:
            sampler = sample_method
            if not hasattr(sampler, "suggest"):
                raise TypeError(
                    "initial_sample_method must be a string name or an object "
                    f"with a suggest() method; got {type(sampler).__name__}"
                )
        return sampler.suggest(num_points)

    def _persistent_result(self, calc_in, persis_info, libE_info):
        """Setup comms with manager, setup gen, loop gen to completion, return gen's results"""
        self.ps = PersistentSupport(libE_info, EVAL_GEN_TAG)

        # If H0 exists, ingest it into the generator before initial suggest
        if calc_in is not None and len(calc_in) > 0:
            self._convert_initial_ingest(calc_in)

        sample_method = self.specs.get("initial_sample_method")
        if sample_method is not None:
            # libEnsemble produces the initial sample, evaluates it, and
            # ingests results into the generator before optimization begins.
            initial_batch = self.specs.get("initial_batch_size")
            if not initial_batch:
                raise ValueError("initial_sample_method requires initial_batch_size to be set in GenSpecs.")
            H_sample = list_dicts_to_np(
                self._create_initial_sample(sample_method, initial_batch),
                dtype=self.specs.get("out"),
                mapping=getattr(self.gen, "variables_mapping", {}),
            )
            tag, Work, H_in = self.ps.send_recv(H_sample)
            if H_in is not None:
                self._convert_initial_ingest(H_in)
            # Generator now has evaluated data — enter the normal loop
            final_H_out = self._loop_over_gen(tag, Work, H_in)
        else:
            # Generator handles its own initial sampling
            H_out = list_dicts_to_np(
                self._get_initial_suggest(libE_info),
                dtype=self.specs.get("out"),
                mapping=getattr(self.gen, "variables_mapping", {}),
            )
            tag, Work, H_in = self.ps.send_recv(H_out)  # evaluate the initial sample
            final_H_out = self._start_generator_loop(tag, Work, H_in)

        self.gen.finalize()
        return final_H_out, FINISHED_PERSISTENT_GEN_TAG

    def _result(self, calc_in: npt.NDArray, persis_info: dict, libE_info: dict) -> (npt.NDArray, dict, int):
        if libE_info.get("persistent"):
            return self._persistent_result(calc_in, persis_info, libE_info)
        raise ValueError(
            "suggest/ingest generators must run in persistent mode. This may be the default in the future."
        )


class LibensembleGenRunner(StandardGenRunner):
    def _align_output_fields(self, arr: npt.NDArray) -> npt.NDArray:
        """Align structured array fields with declared gen_specs['out'] using variables_mapping."""
        if arr is None or len(arr) == 0:
            return arr
        mapping = getattr(self.gen, "variables_mapping", {})
        if not mapping:
            return arr
        output_names = {field[0] for field in self.specs.get("out", [])}
        if not output_names:
            return arr

        to_map = {
            internal: vocs_fields
            for internal, vocs_fields in mapping.items()
            if internal in output_names
            and not all(f in output_names for f in vocs_fields)
            and all(f in arr.dtype.names for f in vocs_fields)
        }
        if to_map:
            arr = map_numpy_array(arr, mapping=to_map)

        to_unmap = {
            internal: vocs_fields
            for internal, vocs_fields in mapping.items()
            if internal in arr.dtype.names
            and all(f in output_names for f in vocs_fields)
            and internal not in output_names
        }
        if to_unmap:
            arr = unmap_numpy_array(arr, mapping=to_unmap)

        return arr

    def _get_initial_suggest(self, libE_info) -> npt.NDArray:
        """Get initial batch from a LibensembleGenerator."""
        initial_batch = self.specs.get("initial_batch_size") or self.specs.get("batch_size") or libE_info["batch_size"]
        H_out = self.gen.suggest_numpy(initial_batch)
        return self._align_output_fields(H_out)

    def _get_points_updates(self, batch_size: int) -> (npt.NDArray, list):
        numpy_out = self._align_output_fields(self.gen.suggest_numpy(batch_size))
        if callable(getattr(self.gen, "suggest_updates", None)):
            updates = self.gen.suggest_updates()
            if updates:
                updates = [self._align_output_fields(u) for u in updates]
        else:
            updates = None
        return numpy_out, updates

    def _unmap_for_ingest(self, x: npt.NDArray) -> npt.NDArray:
        mapping = getattr(self.gen, "variables_mapping", {})
        if not mapping or x is None:
            return x
        to_unmap = {
            internal: vocs_fields
            for internal, vocs_fields in mapping.items()
            if internal in x.dtype.names and not any(f in x.dtype.names for f in vocs_fields)
        }
        if not to_unmap:
            return x
        return unmap_numpy_array(x, mapping=to_unmap)

    def _convert_ingest(self, x: npt.NDArray) -> list:
        self.gen.ingest_numpy(self._unmap_for_ingest(x))

    def _convert_initial_ingest(self, x: npt.NDArray) -> list:
        self.gen.ingest_numpy(self._unmap_for_ingest(x))


class LibensembleGenThreadRunner(StandardGenRunner):
    def _get_initial_suggest(self, _) -> npt.NDArray:
        """Get initial batch from generator based on generator type"""
        return unmap_numpy_array(self.gen.suggest_numpy(), mapping=getattr(self.gen, "variables_mapping", {}))

    def _convert_initial_ingest(self, x: npt.NDArray) -> list:
        self.gen.ingest_numpy(map_numpy_array(x, mapping=getattr(self.gen, "variables_mapping", {})))

    def _suggest_and_send(self):
        """Loop over generator's outbox contents, send to manager"""
        while not self.gen._running_gen_f.outbox.empty():  # recv/send any outstanding messages
            points = unmap_numpy_array(self.gen.suggest_numpy(), mapping=getattr(self.gen, "variables_mapping", {}))
            if callable(getattr(self.gen, "suggest_updates", None)):
                updates = self.gen.suggest_updates()
            else:
                updates = None
            if updates is not None and len(updates):
                self.ps.send(points)
                for i in updates:
                    self.ps.send(i, keep_state=True)  # keep_state since an update doesn't imply "new points"
            else:
                self.ps.send(points)

    def _loop_over_gen(self, *args):
        """Cycle between moving all outbound / inbound messages between threaded gen and manager"""
        while True:
            time.sleep(0.0025)  # dont need to ping the gen relentlessly. Let it calculate. 400hz
            self._suggest_and_send()
            while self.ps.comm.mail_flag():  # receive any new messages from Manager, give all to gen
                tag, _, H_in = self.ps.recv()
                if tag in [STOP_TAG, PERSIS_STOP]:
                    self.gen.ingest_numpy(
                        map_numpy_array(H_in, mapping=getattr(self.gen, "variables_mapping", {})), PERSIS_STOP
                    )
                    return self.gen._running_gen_f.result()
                self.gen.ingest_numpy(map_numpy_array(H_in, mapping=getattr(self.gen, "variables_mapping", {})))
