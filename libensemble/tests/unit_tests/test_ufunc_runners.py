from unittest.mock import Mock

import numpy as np
import pytest
from gest_api.vocs import VOCS

import libensemble.tests.unit_tests.setup as setup
from libensemble.gen_classes.preloaded import PreloadedSampleGenerator
from libensemble.gen_classes.sampling import UniformSample
from libensemble.message_numbers import EVAL_GEN_TAG, PERSIS_STOP
from libensemble.specs import GenSpecs
from libensemble.tools.fields_keys import libE_fields
from libensemble.utils.runners import LibensembleGenRunner, Runner


def get_ufunc_args():
    sim_specs, gen_specs, exit_criteria = setup.make_criteria_and_specs_0()

    L = exit_criteria["sim_max"]
    H = np.zeros(L, dtype=list(set(libE_fields + sim_specs["out"] + gen_specs["out"])))

    H["sim_id"][-L:] = -1
    H["sim_started_time"][-L:] = np.inf

    sim_ids = np.zeros(1, dtype=int)
    Work = {
        "tag": 1,
        "persis_info": {},
        "libE_info": {"H_rows": sim_ids},
        "H_fields": sim_specs["in"],
    }
    calc_in = H[Work["H_fields"]][Work["libE_info"]["H_rows"]]
    return calc_in, sim_specs, gen_specs


def test_normal_runners():
    calc_in, sim_specs, gen_specs = get_ufunc_args()

    simrunner = Runner.from_specs(sim_specs)
    genrunner = Runner.from_specs(gen_specs)
    assert not hasattr(simrunner, "globus_compute_executor") and not hasattr(
        genrunner, "globus_compute_executor"
    ), "Globus Compute use should not be detected without setting endpoint fields"


def test_thread_runners():
    calc_in, sim_specs, gen_specs = get_ufunc_args()

    def tupilize(arg1, arg2):
        return (arg1, arg2)

    sim_specs["threaded"] = True  # TODO: undecided interface
    sim_specs["sim_f"] = tupilize
    persis_info = {"hello": "threads"}

    simrunner = Runner.from_specs(sim_specs)
    result = simrunner._result(calc_in, persis_info, {})
    assert result == (calc_in, persis_info)
    assert hasattr(simrunner, "thread_handle")
    simrunner.shutdown()


def test_persis_info_from_none():
    calc_in, sim_specs, gen_specs = get_ufunc_args()

    def tupilize(arg1, arg2):
        return (arg1, arg2)

    sim_specs["sim_f"] = tupilize
    simrunner = Runner(sim_specs)
    libE_info = {"H_rows": np.array([2, 3, 4]), "workerID": 1, "comm": "fakecomm"}

    result = simrunner.run(calc_in, {"libE_info": libE_info, "persis_info": None, "tag": 1})
    assert result == (calc_in, {})


def test_stopped_generator_delivers_updates_before_return():
    class StoppingSampler(UniformSample):
        def __init__(self, vocs):
            super().__init__(vocs)
            self._stopped = False
            self.updates = []

        def suggest_numpy(self, n_trials):
            if self._stopped:
                return np.zeros(0, dtype=self.np_dtype)
            return super().suggest_numpy(n_trials)

        def ingest_numpy(self, results):
            self.updates.append(results.copy())
            self._stopped = True

        def suggest_updates(self):
            updates, self.updates = self.updates, []
            return updates

    vocs = VOCS(variables={"x0": [0, 1], "x1": [0, 1]}, objectives={"f": "MINIMIZE"})
    generator = StoppingSampler(vocs)
    runner = Runner.from_specs({"generator": generator, "out": [("x", float, 2)], "batch_size": 1})
    feedback = np.array([([0.2, 0.7],)], dtype=[("x", float, 2)])
    runner.ps = Mock()
    runner.ps.send_recv.return_value = (EVAL_GEN_TAG, {}, feedback)

    assert runner._loop_over_gen(EVAL_GEN_TAG, {}, feedback) is None
    assert generator._stopped
    runner.ps.send_recv.assert_called_once()
    sent = runner.ps.send_recv.call_args.args[0]
    assert sent.dtype.names == ("x",)
    assert sent.shape == (1,)
    runner.ps.send.assert_called_once()
    update = runner.ps.send.call_args.args[0]
    assert runner.ps.send.call_args.kwargs == {"keep_state": True}
    np.testing.assert_array_equal(update, feedback)
    assert generator.updates == []


def test_empty_non_stopped_generator_sends_and_ingests_feedback():
    generator = PreloadedSampleGenerator([{"x": 0.5}])
    assert generator.suggest(1) == [{"x": 0.5}]
    generator.ingest = Mock(wraps=generator.ingest)
    runner = Runner.from_specs({"generator": generator, "out": [("x", float)], "batch_size": 1})
    feedback = np.array([(0.5,)], dtype=[("x", float)])
    runner.ps = Mock()
    runner.ps.send_recv.return_value = (PERSIS_STOP, {}, feedback)

    assert runner._loop_over_gen(EVAL_GEN_TAG, {}, feedback) is feedback
    runner.ps.send_recv.assert_called_once()
    sent = runner.ps.send_recv.call_args.args[0]
    assert sent.dtype == feedback.dtype
    assert len(sent) == 0
    runner.ps.send.assert_not_called()
    generator.ingest.assert_called_once_with([{"x": 0.5}])


@pytest.mark.parametrize("case", ["empty", "no_mapping", "no_output"])
def test_align_output_fields_passthrough(case):
    variables = {"x": [0, 1]} if case == "no_mapping" else {"x0": [0, 1], "x1": [0, 1]}
    generator = UniformSample(VOCS(variables=variables, objectives={"f": "MINIMIZE"}))
    output = [] if case == "no_output" else [("x", float, 2)]
    if case == "no_mapping":
        output = [("x", float)]
    specs = GenSpecs(generator=generator, outputs=output)
    runner = Runner.from_specs(specs.model_dump(by_alias=True))
    assert isinstance(runner, LibensembleGenRunner)
    assert bool(generator.variables_mapping) == (case != "no_mapping")
    points = generator.suggest_numpy(0 if case == "empty" else 1)

    assert runner._align_output_fields(points) is points


if __name__ == "__main__":
    test_normal_runners()
    test_thread_runners()
    test_persis_info_from_none()
