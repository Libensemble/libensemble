import multiprocessing
import platform

import pytest

import libensemble.gen_funcs

libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

if platform.system() in ["Linux", "Darwin"]:
    multiprocessing.set_start_method("fork", force=True)

import numpy as np

import libensemble.tests.unit_tests.setup as setup
from libensemble.sim_funcs.six_hump_camel import six_hump_camel_func, six_hump_camel_grad

libE_info = {"comm": {}}


@pytest.mark.extra
def test_persis_aposmm_localopt_test():
    from libensemble.gen_funcs.persistent_aposmm import aposmm

    _, _, gen_specs_0, _, _ = setup.hist_setup1()

    H = np.zeros(4, dtype=[("f", float), ("sim_id", bool), ("dist_to_unit_bounds", float), ("sim_ended", bool)])
    H["sim_ended"] = True
    H["sim_id"] = range(len(H))
    gen_specs_0["user"]["localopt_method"] = "BADNAME"
    gen_specs_0["user"]["ub"] = np.ones(2)
    gen_specs_0["user"]["lb"] = np.zeros(2)

    try:
        aposmm(H, {}, gen_specs_0, libE_info)
    except NotImplementedError:
        assert 1, "Failed because method is unknown."
    else:
        assert 0


@pytest.mark.extra
def test_update_history_optimal():
    from libensemble.gen_funcs.persistent_aposmm import update_history_optimal

    hist, _, _, _, _ = setup.hist_setup1(n=2)

    H = hist.H

    H["sim_ended"] = True
    H["sim_id"] = range(len(H))
    H["f"][0] = -1e-8
    H["x_on_cube"][-1] = 1e-10

    # Perturb x_opt point to test the case where the reported minimum isn't
    # exactly in H. Also, a point in the neighborhood of x_opt has a better
    # function value.
    opt_ind = update_history_optimal(H["x_on_cube"][-1] + 1e-12, 1, H, np.arange(len(H)))

    assert opt_ind == 9, "Wrong point declared minimum"


def combined_func(x):
    return six_hump_camel_func(x), six_hump_camel_grad(x)


@pytest.mark.extra
def test_standalone_persistent_aposmm():

    import libensemble.gen_funcs
    from libensemble.message_numbers import FINISHED_PERSISTENT_GEN_TAG
    from libensemble.sim_funcs.six_hump_camel import six_hump_camel_func, six_hump_camel_grad
    from libensemble.tests.regression_tests.support import six_hump_camel_minima as minima

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"
    from libensemble.gen_funcs.persistent_aposmm import aposmm

    persis_info = {"rand_stream": np.random.default_rng(1), "nworkers": 4}

    n = 2
    eval_max = 2000

    gen_out = [("x", float, n), ("x_on_cube", float, n), ("sim_id", int), ("local_min", bool), ("local_pt", bool)]

    gen_specs = {
        "in": ["x", "f", "grad", "local_pt", "sim_id", "sim_ended", "x_on_cube", "local_min"],
        "out": gen_out,
        "user": {
            "initial_sample_size": 100,
            # 'localopt_method': 'LD_MMA', # Needs gradients
            "sample_points": np.round(minima, 1),
            "localopt_method": "scipy_Nelder-Mead",
            "standalone": {
                "eval_max": eval_max,
                "obj_func": six_hump_camel_func,
                "grad_func": six_hump_camel_grad,
            },
            "opt_return_codes": [0],
            "nu": 1e-8,
            "mu": 1e-8,
            "dist_to_bound_multiple": 0.01,
            "max_active_runs": 6,
            "lb": np.array([-3, -2]),
            "ub": np.array([3, 2]),
        },
    }
    H = []
    H, persis_info, exit_code = aposmm(H, persis_info, gen_specs, libE_info)
    assert exit_code == FINISHED_PERSISTENT_GEN_TAG, "Standalone persistent_aposmm didn't exit correctly"
    assert np.sum(H["sim_ended"]) >= eval_max, "Standalone persistent_aposmm, didn't evaluate enough points"
    assert persis_info.get("run_order"), "Standalone persistent_aposmm didn't do any localopt runs"

    tol = 1e-3
    min_found = 0
    for m in minima:
        # The minima are known on this test problem.
        # We use their values to test APOSMM has identified all minima
        print(np.min(np.sum((H[H["local_min"]]["x"] - m) ** 2, 1)), flush=True)
        if np.min(np.sum((H[H["local_min"]]["x"] - m) ** 2, 1)) < tol:
            min_found += 1
    assert min_found >= 4, f"Found {min_found} minima"


def _evaluate_aposmm_instance(my_APOSMM, minimum_minima=6):
    from libensemble.message_numbers import FINISHED_PERSISTENT_GEN_TAG
    from libensemble.sim_funcs.six_hump_camel import six_hump_camel_func
    from libensemble.tests.regression_tests.support import six_hump_camel_minima as minima

    initial_sample = my_APOSMM.suggest(100)

    total_evals = 0
    eval_max = 2000

    for point in initial_sample:
        point["energy"] = six_hump_camel_func(np.array([point["core"], point["edge"]]))
        total_evals += 1

    my_APOSMM.ingest(initial_sample)

    potential_minima = []

    while total_evals < eval_max:

        sample, detected_minima = my_APOSMM.suggest(6), my_APOSMM.suggest_updates()
        if len(detected_minima):
            for m in detected_minima:
                potential_minima.append(m)
        for point in sample:
            point["energy"] = six_hump_camel_func(np.array([point["core"], point["edge"]]))
            total_evals += 1
        my_APOSMM.ingest(sample)
    my_APOSMM.finalize()
    H, persis_info, exit_code = my_APOSMM.export()

    assert exit_code == FINISHED_PERSISTENT_GEN_TAG, "Standalone persistent_aposmm didn't exit correctly"
    assert persis_info.get("run_order"), "Standalone persistent_aposmm didn't do any localopt runs"

    assert len(potential_minima) >= 6, f"Found {len(potential_minima)} minima"

    tol = 1e-3
    min_found = 0
    for m in minima:
        # The minima are known on this test problem.
        # We use their values to test APOSMM has identified all minima
        print(np.min(np.sum((H[H["local_min"]]["x"] - m) ** 2, 1)), flush=True)
        if np.min(np.sum((H[H["local_min"]]["x"] - m) ** 2, 1)) < tol:
            min_found += 1
    assert min_found >= minimum_minima, f"Found {min_found} minima"


@pytest.mark.extra
def test_standalone_persistent_aposmm_combined_func():

    import libensemble.gen_funcs
    from libensemble.message_numbers import FINISHED_PERSISTENT_GEN_TAG
    from libensemble.tests.regression_tests.support import six_hump_camel_minima as minima

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"
    from libensemble.gen_funcs.persistent_aposmm import aposmm

    persis_info = {"rand_stream": np.random.default_rng(1), "nworkers": 4}

    n = 2
    eval_max = 100

    gen_out = [("x", float, n), ("x_on_cube", float, n), ("sim_id", int), ("local_min", bool), ("local_pt", bool)]

    gen_specs = {
        "in": ["x", "f", "grad", "local_pt", "sim_id", "sim_ended", "x_on_cube", "local_min"],
        "out": gen_out,
        "user": {
            "initial_sample_size": 100,
            # 'localopt_method': 'LD_MMA', # Needs gradients
            "sample_points": np.round(minima, 1),
            "localopt_method": "scipy_Nelder-Mead",
            "standalone": {"eval_max": eval_max, "obj_and_grad_func": combined_func},
            "opt_return_codes": [0],
            "nu": 1e-8,
            "mu": 1e-8,
            "dist_to_bound_multiple": 0.01,
            "max_active_runs": 6,
            "lb": np.array([-3, -2]),
            "ub": np.array([3, 2]),
        },
    }

    H = []
    persis_info = {"rand_stream": np.random.default_rng(1), "nworkers": 3}
    H, persis_info, exit_code = aposmm(H, persis_info, gen_specs, libE_info)

    assert exit_code == FINISHED_PERSISTENT_GEN_TAG, "Standalone persistent_aposmm didn't exit correctly"
    assert np.sum(H["sim_ended"]) >= eval_max, "Standalone persistent_aposmm, didn't evaluate enough points"
    assert persis_info.get("run_order"), "Standalone persistent_aposmm didn't do any localopt runs"


@pytest.mark.extra
def test_asktell_with_persistent_aposmm():

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM
    from libensemble.tests.regression_tests.support import six_hump_camel_minima as minima

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    variables = {"core": [-3, 3], "edge": [-2, 2]}
    objectives = {"energy": "MINIMIZE"}

    variables_mapping = {
        "x": ["core", "edge"],
        "f": ["energy"],
    }

    vocs = VOCS(variables=variables, objectives=objectives)

    my_APOSMM = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=100,
        variables_mapping=variables_mapping,
        sample_points=np.round(minima, 1),
        localopt_method="scipy_Nelder-Mead",
        opt_return_codes=[0],
        nu=1e-8,
        mu=1e-8,
        dist_to_bound_multiple=0.01,
    )

    _evaluate_aposmm_instance(my_APOSMM)


@pytest.mark.extra
def test_asktell_errors():

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    variables = {"core": [-3, 3], "edge": [-2, 2]}
    objectives = {"energy": "MINIMIZE"}

    variables_mapping = {
        "x": ["core", "edge"],
        "f": ["energy"],
    }

    vocs = VOCS(
        variables=variables,
        objectives=objectives,
        constraints={"c1": ["LESS_THAN", 0]},
        constants={"alpha": 0.55},
        observables={"o1"},
    )
    with pytest.raises(ValueError):
        APOSMM(
            vocs,
            max_active_runs=6,
            variables_mapping={"x": ["missing"], "f": ["energy"]},
            initial_sample_size=100,
        )

    vocs = VOCS(variables=variables, objectives=objectives)

    my_APOSMM = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=6,
        variables_mapping=variables_mapping,
        localopt_method="scipy_Nelder-Mead",
        opt_return_codes=[0],
        nu=1e-8,
        mu=1e-8,
        dist_to_bound_multiple=0.01,
    )

    my_APOSMM.suggest()
    with pytest.raises(RuntimeError):
        my_APOSMM.suggest()
        pytest.fail("Should've failed on consecutive empty suggests")

    my_APOSMM = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=6,
        variables_mapping=variables_mapping,
        localopt_method="scipy_Nelder-Mead",
        opt_return_codes=[0],
        nu=1e-8,
        mu=1e-8,
        dist_to_bound_multiple=0.5,
    )

    with pytest.raises(RuntimeError):
        my_APOSMM.finalize()
        pytest.fail("Should've failed on finalize before start")

    my_APOSMM = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=6,
        variables_mapping=variables_mapping,
        localopt_method="scipy_Nelder-Mead",
        opt_return_codes=[0],
        nu=1e-8,
        mu=1e-8,
        dist_to_bound_multiple=0.01,
    )

    my_APOSMM.suggest()
    with pytest.raises(RuntimeError):
        my_APOSMM.setup()
        pytest.fail("Should've failed on consecutive setup")
    my_APOSMM.finalize()

    from libensemble.utils.runners import Runner

    def gest_style_sim(_):
        return {"energy": 0.0}

    runner = Runner({"sim_f": gest_style_sim})
    with pytest.raises(AttributeError, match="SimSpecs.simulator"):
        runner.run(np.zeros(1), {"persis_info": {}, "libE_info": {}})


@pytest.mark.extra
def test_asktell_ingest_first():
    from math import gamma, pi, sqrt

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM
    from libensemble.sim_funcs.six_hump_camel import six_hump_camel_func
    from libensemble.tests.regression_tests.support import six_hump_camel_minima as minima

    libensemble.gen_funcs.rc.aposmm_optimizers = "nlopt"

    n = 2

    variables = {"core": [-3, 3], "edge": [-2, 2]}
    objectives = {"energy": "MINIMIZE"}

    variables_mapping = {
        "x": ["core", "edge"],
        "f": ["energy"],
    }

    vocs = VOCS(variables=variables, objectives=objectives)

    my_APOSMM = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=6,
        variables_mapping=variables_mapping,
        localopt_method="LN_BOBYQA",
        opt_return_codes=[0],
        rk_const=0.5 * ((gamma(1 + (n / 2)) * 5) ** (1 / n)) / sqrt(pi),
        xtol_abs=1e-6,
        ftol_abs=1e-6,
        dist_to_bound_multiple=0.01,
    )

    initial_sample = [
        {
            "core": minima[i][0],
            "edge": minima[i][1],
            "energy": six_hump_camel_func(np.array([minima[i][0], minima[i][1]])),
        }
        for i in range(6)
    ]
    my_APOSMM.ingest(initial_sample)

    total_evals = 0
    eval_max = 2000

    potential_minima = []

    while total_evals < eval_max:

        sample, detected_minima = my_APOSMM.suggest(6), my_APOSMM.suggest_updates()
        if len(detected_minima):
            for m in detected_minima:
                potential_minima.append(m)
        for point in sample:
            point["energy"] = six_hump_camel_func(np.array([point["core"], point["edge"]]))
            total_evals += 1
        my_APOSMM.ingest(sample)
    my_APOSMM.finalize()
    H, persis_info, exit_code = my_APOSMM.export()

    assert persis_info.get("run_order"), "Standalone persistent_aposmm didn't do any localopt runs"

    assert len(potential_minima) >= 6, f"Found {len(potential_minima)} minima"

    tol = 1e-4
    min_found = 0
    for m in minima:
        # The minima are known on this test problem.
        # We use their values to test APOSMM has identified all minima
        print(np.min(np.sum((H[H["local_min"]]["x"] - m) ** 2, 1)), flush=True)
        if np.min(np.sum((H[H["local_min"]]["x"] - m) ** 2, 1)) < tol:
            min_found += 1
    assert min_found >= 4, f"Found {min_found} minima"


@pytest.mark.extra
def test_asktell_consecutive_during_sample():
    """Test consecutive suggest and ingest during sample"""

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM
    from libensemble.tests.regression_tests.support import six_hump_camel_minima as minima

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    variables = {"core": [-3, 3], "edge": [-2, 2]}
    objectives = {"energy": "MINIMIZE"}

    variables_mapping = {
        "x": ["core", "edge"],
        "f": ["energy"],
    }

    vocs = VOCS(variables=variables, objectives=objectives)

    my_APOSMM = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=6,
        variables_mapping=variables_mapping,
        localopt_method="scipy_Nelder-Mead",
        opt_return_codes=[0],
        nu=1e-8,
        mu=1e-8,
        dist_to_bound_multiple=0.01,
    )

    # Test consecutive suggest
    first = my_APOSMM.suggest(1)
    first[0]["energy"] = six_hump_camel_func(np.array([first[0]["core"], first[0]["edge"]]))
    my_APOSMM.ingest(first)
    second = my_APOSMM.suggest(1)
    second += my_APOSMM.suggest(4)
    for point in second:
        point["energy"] = six_hump_camel_func(np.array([point["core"], point["edge"]]))
    # Test consecutive ingest
    my_APOSMM.ingest(second[:3])
    my_APOSMM.ingest(second[3:])

    total_evals = 0
    eval_max = 2000

    potential_minima = []

    while total_evals < eval_max:

        sample, detected_minima = my_APOSMM.suggest(3), my_APOSMM.suggest_updates()
        sample += my_APOSMM.suggest(3)
        if len(detected_minima):
            for m in detected_minima:
                potential_minima.append(m)
        for point in sample:
            point["energy"] = six_hump_camel_func(np.array([point["core"], point["edge"]]))
            total_evals += 1
        my_APOSMM.ingest(sample)

    my_APOSMM.finalize()
    H, persis_info, exit_code = my_APOSMM.export()

    assert persis_info.get("run_order"), "Standalone persistent_aposmm didn't do any localopt runs"

    assert len(potential_minima) >= 6, f"Found {len(potential_minima)} minima"

    tol = 1e-3
    min_found = 0
    for m in minima:
        # The minima are known on this test problem.
        # We use their values to test APOSMM has identified all minima
        print(np.min(np.sum((H[H["local_min"]]["x"] - m) ** 2, 1)), flush=True)
        if np.min(np.sum((H[H["local_min"]]["x"] - m) ** 2, 1)) < tol:
            min_found += 1
    assert min_found >= 4, f"Found {min_found} minima"


def _run_aposmm_export_test(variables_mapping):
    """Helper function to run APOSMM export tests with given variables_mapping"""
    from gest_api.vocs import VOCS

    from libensemble.gen_classes import APOSMM
    from libensemble.specs import GenSpecs

    variables = {
        "core": [-3, 3],
        "edge": [-2, 2],
    }
    objectives = {"energy": "MINIMIZE"}

    vocs = VOCS(variables=variables, objectives=objectives)
    aposmm = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=10,
        variables_mapping=variables_mapping,
        localopt_method="scipy_Nelder-Mead",
        opt_return_codes=[0],
        nu=1e-8,
        mu=1e-8,
        dist_to_bound_multiple=0.01,
    )
    specs = GenSpecs(generator=aposmm, vocs=vocs)
    assert "x_on_cube" not in [field[0] for field in specs.outputs]
    assert "x_on_cube" not in specs.persis_in
    H, _, _ = aposmm.export()
    assert H is None  # Should be None before finalize
    # Test export after suggest/ingest cycle
    sample = aposmm.suggest(5)
    for point in sample:
        point["energy"] = 1.0  # Mock evaluation
    aposmm.ingest(sample)
    aposmm.finalize()

    # Test export with unmapped fields
    H, _, _ = aposmm.export()
    if H is not None:
        assert "x" in H.dtype.names and H["x"].ndim == 2
        assert "x_on_cube" in H.dtype.names and H["x_on_cube"].ndim == 2
        assert "f" in H.dtype.names and H["f"].ndim == 1

    # Test export with vocs_field_names
    H_unmapped, _, _ = aposmm.export(vocs_field_names=True)
    print(f"H_unmapped: {H_unmapped}")  # Debug
    if H_unmapped is not None:
        assert "core" in H_unmapped.dtype.names
        assert "edge" in H_unmapped.dtype.names
        assert "energy" in H_unmapped.dtype.names
    # Test export with as_dicts
    H_dicts, _, _ = aposmm.export(as_dicts=True)
    assert isinstance(H_dicts, list)
    assert isinstance(H_dicts[0], dict)
    assert "x" in H_dicts[0]  # x remains as array
    assert "f" in H_dicts[0]
    # Test export with both options
    H_both, _, _ = aposmm.export(vocs_field_names=True, as_dicts=True)
    assert isinstance(H_both, list)
    assert "core" in H_both[0]
    assert "edge" in H_both[0]
    assert "energy" in H_both[0]


@pytest.mark.extra
def test_aposmm_export():
    """Test APOSMM export function with different options"""

    mapping = {"x": ["core", "edge"], "f": ["energy"]}
    _run_aposmm_export_test(mapping)


@pytest.mark.extra
def test_aposmm_no_x_mapping():
    """Test APOSMM raises ValueError when no variables mapped to 'x'."""

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    variables = {"core": [-3, 3], "edge": [-2, 2]}
    objectives = {"energy": "MINIMIZE"}

    vocs = VOCS(variables=variables, objectives=objectives)

    with pytest.raises(ValueError, match="requires at least one variable mapped to 'x'"):
        APOSMM(
            vocs,
            max_active_runs=6,
            initial_sample_size=6,
            variables_mapping={"x": [], "f": ["energy"]},
        )


@pytest.mark.extra
def test_aposmm_components_in_kwargs():
    """Test that 'components' in kwargs adds 'fvec' to persis_in."""

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    variables = {"core": [-3, 3], "edge": [-2, 2]}
    objectives = {"energy": "MINIMIZE"}

    variables_mapping = {
        "x": ["core", "edge"],
        "f": ["energy"],
    }

    vocs = VOCS(variables=variables, objectives=objectives)

    my_aposmm = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=6,
        variables_mapping=variables_mapping,
        localopt_method="scipy_Nelder-Mead",
        components=2,
    )
    assert "fvec" in my_aposmm.gen_specs["persis_in"]


@pytest.mark.extra
def test_aposmm_remove_internal_coordinates_none():
    """Test _remove_internal_coordinates handles None input."""

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    variables = {"core": [-3, 3], "edge": [-2, 2]}
    objectives = {"energy": "MINIMIZE"}

    variables_mapping = {
        "x": ["core", "edge"],
        "f": ["energy"],
    }

    vocs = VOCS(variables=variables, objectives=objectives)

    my_aposmm = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=6,
        variables_mapping=variables_mapping,
    )
    assert my_aposmm._remove_internal_coordinates(None) is None


@pytest.mark.extra
def test_aposmm_remove_internal_coordinates_no_fields():
    """Test _remove_internal_coordinates returns same array when no internal fields to remove."""

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    variables = {"core": [-3, 3], "edge": [-2, 2]}
    objectives = {"energy": "MINIMIZE"}

    variables_mapping = {
        "x": ["core", "edge"],
        "f": ["energy"],
    }

    vocs = VOCS(variables=variables, objectives=objectives)

    my_aposmm = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=6,
        variables_mapping=variables_mapping,
    )
    dtype = [("x", float, 2), ("f", float)]
    results = np.zeros(3, dtype=dtype)
    output = my_aposmm._remove_internal_coordinates(results)
    assert output is results


@pytest.mark.extra
def test_aposmm_add_internal_coordinates_none_or_empty():
    """Test _add_internal_coordinates handles None or empty input."""

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    variables = {"core": [-3, 3], "edge": [-2, 2]}
    objectives = {"energy": "MINIMIZE"}

    variables_mapping = {
        "x": ["core", "edge"],
        "f": ["energy"],
    }

    vocs = VOCS(variables=variables, objectives=objectives)

    my_aposmm = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=6,
        variables_mapping=variables_mapping,
    )
    assert my_aposmm._add_internal_coordinates(None) is None
    assert my_aposmm._add_internal_coordinates(np.array([])) is not None


@pytest.mark.extra
def test_aposmm_add_internal_coordinates_missing_x():
    """Test _add_internal_coordinates raises ValueError when 'x' missing after mapping."""

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    variables = {"core": [-3, 3], "edge": [-2, 2]}
    objectives = {"energy": "MINIMIZE"}

    vocs = VOCS(variables=variables, objectives=objectives)

    my_aposmm = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=6,
        variables_mapping={"f": ["energy"]},
    )
    dtype = [("energy", float)]
    results = np.zeros(3, dtype=dtype)
    with pytest.raises(ValueError, match="must include the 'x' variable"):
        my_aposmm._add_internal_coordinates(results)


@pytest.mark.extra
def test_aposmm_add_internal_coordinates_with_internal_vocs_fields():
    """Test _add_internal_coordinates removes internal vocs fields during ingest."""

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    variables = {"core": [-3, 3], "edge": [-2, 2]}
    objectives = {"energy": "MINIMIZE"}

    variables_mapping = {
        "x": ["core", "edge"],
        "f": ["energy"],
        "x_on_cube": ["extra"],
    }

    vocs = VOCS(variables=variables, objectives=objectives)

    my_aposmm = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=6,
        variables_mapping=variables_mapping,
    )
    # Results with already-mapped 'x' and 'f', plus an internal vocs field 'extra'
    dtype = [("x", float, 2), ("f", float), ("extra", float, 2)]
    results = np.zeros(3, dtype=dtype)
    results["x"] = [[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]]
    results["f"] = [1.0, 2.0, 3.0]
    results["extra"] = [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]

    output = my_aposmm._add_internal_coordinates(results)
    # The 'extra' field should be stripped, 'x_on_cube' should be added
    assert "extra" not in output.dtype.names
    assert "x_on_cube" in output.dtype.names


@pytest.mark.extra
def test_aposmm_internal_slot_in_data_with_id():
    """Test initial sample ingest handles out-of-order _id slotting into local_H."""

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    variables = {"core": [-3, 3], "edge": [-2, 2]}
    objectives = {"energy": "MINIMIZE"}

    variables_mapping = {
        "x": ["core", "edge"],
        "f": ["energy"],
    }

    vocs = VOCS(variables=variables, objectives=objectives)

    my_aposmm = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=10,
        variables_mapping=variables_mapping,
        localopt_method="scipy_Nelder-Mead",
    )
    suggested = my_aposmm.suggest(10)
    assert all("_id" in pt for pt in suggested)

    # Ingest a subset out of order by _id and verify it lands at the matching local_H rows
    subset = [dict(suggested[5], energy=50.0), dict(suggested[2], energy=20.0), dict(suggested[8], energy=80.0)]
    my_aposmm.ingest(subset)

    assert my_aposmm.local_H["f"][5] == 50.0 and my_aposmm.local_H["sim_ended"][5]
    assert my_aposmm.local_H["f"][2] == 20.0 and my_aposmm.local_H["sim_ended"][2]
    assert my_aposmm.local_H["f"][8] == 80.0 and my_aposmm.local_H["sim_ended"][8]
    assert not my_aposmm.local_H["sim_ended"][0]
    assert my_aposmm._n_s == 3


@pytest.mark.extra
def test_aposmm_initial_sample_ingest_without_valid_ids():
    from gest_api.vocs import VOCS

    from libensemble.gen_classes import APOSMM

    vocs = VOCS(variables={"core": [-3, 3], "edge": [-2, 2]}, objectives={"energy": "MINIMIZE"})
    aposmm = APOSMM(vocs, max_active_runs=2, initial_sample_size=4)
    points = aposmm.suggest(4)

    first = [{k: v for k, v in point.items() if k != "_id"} for point in points[:2]]
    for i, point in enumerate(first):
        point["energy"] = float(i + 1)
    aposmm.ingest(first)
    np.testing.assert_array_equal(aposmm.local_H["sim_ended"], [True, True, False, False])
    np.testing.assert_array_equal(aposmm.local_H["f"][:2], [1.0, 2.0])
    assert aposmm._n_s == 2

    remaining = [dict(points[2], energy=3.0), dict(points[3], energy=4.0), dict(points[0], energy=5.0)]
    remaining[-1]["_id"] = 999
    aposmm.ingest(remaining)
    np.testing.assert_array_equal(aposmm.local_H["sim_id"], np.arange(5))
    np.testing.assert_array_equal(aposmm.local_H["sim_ended"], np.ones(5, dtype=bool))
    np.testing.assert_array_equal(aposmm.local_H["f"], [1.0, 2.0, 3.0, 4.0, 5.0])
    np.testing.assert_allclose(aposmm.local_H["x"][4], [points[0]["core"], points[0]["edge"]])
    assert aposmm._n_s == 5
    assert aposmm._told_initial_sample
    aposmm.finalize()


@pytest.mark.extra
def test_aposmm_ingest_first_scalar_coordinates_and_ids():
    from gest_api.vocs import VOCS

    from libensemble.gen_classes import APOSMM

    vocs = VOCS(variables={"position": [-2, 2]}, objectives={"energy": "MINIMIZE"})
    aposmm = APOSMM(vocs, max_active_runs=2, initial_sample_size=3)
    aposmm.ingest([{"position": -2.0, "energy": 4.0, "_id": 42, "measurement": 10.0}])

    np.testing.assert_array_equal(aposmm.local_H["sim_id"], [0])
    np.testing.assert_allclose(aposmm.local_H["x"][:, 0], [-2.0])
    np.testing.assert_allclose(aposmm.local_H["x_on_cube"][:, 0], [0.0])
    np.testing.assert_array_equal(aposmm.local_H["f"], [4.0])
    np.testing.assert_array_equal(aposmm.local_H["sim_ended"], [True])
    assert "measurement" not in aposmm.local_H.dtype.names
    assert aposmm._n_s == 1
    assert not aposmm._told_initial_sample
    aposmm.finalize()


@pytest.mark.extra
def test_aposmm_ingest_first_scalar_batch():
    from gest_api.vocs import VOCS

    from libensemble.gen_classes import APOSMM

    vocs = VOCS(variables={"position": [-2, 2]}, objectives={"energy": "MINIMIZE"})
    aposmm = APOSMM(vocs, max_active_runs=2, initial_sample_size=3)
    aposmm.ingest(
        [
            {"position": -2.0, "energy": 4.0, "_id": 42},
            {"position": 0.0, "energy": 0.0, "_id": 43},
        ]
    )
    np.testing.assert_array_equal(aposmm.local_H["sim_id"], [0, 1])
    np.testing.assert_allclose(aposmm.local_H["x"][:, 0], [-2.0, 0.0])
    np.testing.assert_allclose(aposmm.local_H["x_on_cube"][:, 0], [0.0, 0.5])
    aposmm.finalize()


@pytest.mark.extra
def test_aposmm_rejects_scalar_x_for_multidimensional_problem():
    from gest_api.vocs import VOCS

    from libensemble.gen_classes import APOSMM

    vocs = VOCS(variables={"core": [-3, 3], "edge": [-2, 2]}, objectives={"energy": "MINIMIZE"})
    aposmm = APOSMM(vocs, max_active_runs=2, initial_sample_size=3)
    results = np.array([(0.1, 1.0), (0.2, 2.0)], dtype=[("x", float), ("f", float)])
    with pytest.raises(ValueError, match="Scalar 'x' is only valid"):
        aposmm.ingest_numpy(results)
    assert len(aposmm.local_H) == 0
    aposmm.finalize()


@pytest.mark.extra
@pytest.mark.parametrize("invalid_id", [None, -1, 2])
def test_aposmm_rejects_invalid_main_phase_ids(invalid_id):
    from gest_api.vocs import VOCS

    from libensemble.gen_classes import APOSMM

    vocs = VOCS(variables={"position": [-2, 2]}, objectives={"energy": "MINIMIZE"})
    aposmm = APOSMM(vocs, max_active_runs=2, initial_sample_size=2)
    points = aposmm.suggest(2)
    for point in points:
        point["energy"] = point["position"] ** 2
    aposmm.ingest(points)
    previous_history = aposmm.local_H.copy()

    result = dict(points[0], energy=10.0)
    if invalid_id is None:
        del result["_id"]
        error, message = ValueError, "must include 'sim_id' or '_id'"
    else:
        result["_id"] = invalid_id
        error, message = IndexError, f"Unknown sim_id {invalid_id}"
    aposmm.ingest([result])
    with pytest.raises(error, match=message):
        aposmm.suggest(1)
    np.testing.assert_array_equal(aposmm.local_H, previous_history)
    aposmm.finalize()


@pytest.mark.extra
def test_aposmm_ingest_none_and_stop():
    from gest_api.vocs import VOCS

    from libensemble.gen_classes import APOSMM
    from libensemble.message_numbers import FINISHED_PERSISTENT_GEN_TAG, PERSIS_STOP

    vocs = VOCS(variables={"core": [-3, 3], "edge": [-2, 2]}, objectives={"energy": "MINIMIZE"})
    aposmm = APOSMM(vocs, max_active_runs=2, initial_sample_size=3)
    aposmm.ingest_numpy(None)
    assert aposmm.export() == (None, None, None)
    assert aposmm._first_called_method is None

    points = aposmm.suggest(3)
    for i, point in enumerate(points):
        point["energy"] = float(i)
    aposmm.ingest(points)
    aposmm.ingest([dict(points[0], energy=10.0)])
    assert len(aposmm._pending_results) == 1
    aposmm.ingest_numpy(None)
    assert len(aposmm._pending_results) == 1
    assert aposmm.export() == (None, None, None)

    aposmm.ingest_numpy(None, PERSIS_STOP)
    history, persis_info, tag = aposmm.export()
    assert tag == FINISHED_PERSISTENT_GEN_TAG
    assert history["f"][0] == 10.0
    assert not aposmm._pending_results
    assert persis_info["run_order"] == {}


@pytest.mark.extra
def test_aposmm_consecutive_ingest_and_no_local_min_leak():
    """Verify consecutive ingests in main phase are all processed and suggest never returns local_min rows."""

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM
    from libensemble.tests.regression_tests.support import six_hump_camel_minima as minima

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    vocs = VOCS(variables={"core": [-3, 3], "edge": [-2, 2]}, objectives={"energy": "MINIMIZE"})
    my_aposmm = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=20,
        variables_mapping={"x": ["core", "edge"], "f": ["energy"]},
        sample_points=np.round(minima, 1),
        localopt_method="scipy_Nelder-Mead",
        opt_return_codes=[0],
        nu=1e-8,
        mu=1e-8,
        dist_to_bound_multiple=0.01,
    )

    init_pts = my_aposmm.suggest(20)
    for pt in init_pts:
        pt["energy"] = six_hump_camel_func(np.array([pt["core"], pt["edge"]]))
    my_aposmm.ingest(init_pts)

    total_evals = 0
    seen_ids = {pt["_id"] for pt in init_pts}
    detected_minima = []
    evaluated = {}
    replayed_stale_result = False
    while total_evals < 600:
        batch = my_aposmm.suggest(6)
        updates = my_aposmm.suggest_updates()
        detected_minima.extend(updates)
        for child_idx in my_aposmm._ended_runs:
            if replayed_stale_result:
                break
            stale_ids = [sid for sid in my_aposmm._run_order[child_idx] if sid in evaluated]
            if stale_ids:
                my_aposmm.ingest([evaluated[stale_ids[0]]])
                replayed_stale_result = True
        for point in batch:
            if point["local_pt"]:
                assert len(my_aposmm._sim_id_to_child_inds[point["_id"]]) == 1
            evaluated[point["_id"]] = point

        # No suggested point should already be marked local_min or duplicate an earlier _id
        for pt in batch:
            assert not pt["local_min"]
            assert pt["_id"] not in seen_ids
            seen_ids.add(pt["_id"])
            pt["energy"] = six_hump_camel_func(np.array([pt["core"], pt["edge"]]))
            total_evals += 1
        # Split into two consecutive ingests before the next suggest
        mid = len(batch) // 2
        if mid > 0:
            my_aposmm.ingest(batch[:mid])
            my_aposmm.ingest(batch[mid:])
        else:
            my_aposmm.ingest(batch)

    my_aposmm.finalize()
    H, persis_info, _ = my_aposmm.export()
    assert persis_info.get("run_order")
    assert len(detected_minima) >= 1
    assert replayed_stale_result
    assert np.all(H["sim_ended"][list(seen_ids)])


@pytest.mark.extra
def test_aposmm_stop_after_k_minima():
    """Verify stop_after_k_minima cleanly stops APOSMM and returns empty suggestions."""

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM
    from libensemble.tests.regression_tests.support import six_hump_camel_minima as minima

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    vocs = VOCS(variables={"core": [-3, 3], "edge": [-2, 2]}, objectives={"energy": "MINIMIZE"})
    my_aposmm = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=20,
        variables_mapping={"x": ["core", "edge"], "f": ["energy"]},
        sample_points=np.round(minima, 1),
        localopt_method="scipy_Nelder-Mead",
        opt_return_codes=[0],
        nu=1e-8,
        mu=1e-8,
        dist_to_bound_multiple=0.01,
        stop_after_k_minima=2,
    )

    init_pts = my_aposmm.suggest(20)
    for pt in init_pts:
        pt["energy"] = six_hump_camel_func(np.array([pt["core"], pt["edge"]]))
    my_aposmm.ingest(init_pts)

    stopped = False
    for _ in range(300):
        batch = my_aposmm.suggest(6)
        if len(batch) == 0:
            stopped = True
            break
        for pt in batch:
            pt["energy"] = six_hump_camel_func(np.array([pt["core"], pt["edge"]]))
        my_aposmm.ingest(batch)

    assert stopped, "APOSMM did not stop after stop_after_k_minima was reached"
    assert my_aposmm._stopped
    for _ in range(2):
        empty = my_aposmm.suggest_numpy(6)
        assert len(empty) == 0
        assert "sim_id" in empty.dtype.names
        assert "x_on_cube" not in empty.dtype.names
        assert my_aposmm.suggest(6) == []
    my_aposmm.finalize()
    H, _, _ = my_aposmm.export()
    assert np.sum(H["local_min"]) >= 2


@pytest.mark.extra
def test_aposmm_genspecs_omits_mapped_internal_x():
    """GenSpecs with VOCS and APOSMM should expose VOCS variables without a duplicate 'x' column."""

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM
    from libensemble.specs import GenSpecs

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    vocs = VOCS(variables={"x0": [-3, 3], "x1": [-2, 2]}, objectives={"f": "MINIMIZE"})
    aposmm = APOSMM(vocs, max_active_runs=4, initial_sample_size=10)
    specs = GenSpecs(generator=aposmm, vocs=vocs)
    out_names = {f[0] for f in specs.outputs}
    assert {"x0", "x1", "sim_id", "local_min", "local_pt"}.issubset(out_names)
    assert "x" not in out_names
    assert "x_on_cube" not in out_names


@pytest.mark.extra
def test_aposmm_periodic_vocs():
    """Test APOSMM with periodic variables."""

    from gest_api.vocs import VOCS

    import libensemble.gen_funcs
    from libensemble.gen_classes import APOSMM

    libensemble.gen_funcs.rc.aposmm_optimizers = "scipy"

    variables = {"core": [-3, 3], "edge": [-2, 2]}
    objectives = {"energy": "MINIMIZE"}

    variables_mapping = {
        "x": ["core", "edge"],
        "f": ["energy"],
    }

    vocs = VOCS(variables=variables, objectives=objectives)

    my_aposmm = APOSMM(
        vocs,
        max_active_runs=6,
        initial_sample_size=6,
        variables_mapping=variables_mapping,
        localopt_method="scipy_Nelder-Mead",
        periodic=True,
    )
    dtype = [("core", float), ("edge", float), ("energy", float)]
    results = np.zeros(3, dtype=dtype)
    results["core"] = [-3.0, 0.0, 3.0]
    results["edge"] = [-2.0, 0.0, 2.0]
    results["energy"] = [1.0, 2.0, 3.0]

    output = my_aposmm._add_internal_coordinates(results)
    # x_on_cube should be wrapped due to periodic
    assert "x_on_cube" in output.dtype.names
    # core=3.0 maps to x_on_cube=1.0, then wrapped to 0.0 with periodic
    assert output["x_on_cube"][2][0] == 0.0


if __name__ == "__main__":
    test_persis_aposmm_localopt_test()
    test_update_history_optimal()
    test_standalone_persistent_aposmm()
    test_standalone_persistent_aposmm_combined_func()
    test_asktell_with_persistent_aposmm()
    test_asktell_ingest_first()
    test_asktell_consecutive_during_sample()
    test_asktell_errors()
    test_aposmm_export()
    test_aposmm_no_x_mapping()
    test_aposmm_components_in_kwargs()
    test_aposmm_remove_internal_coordinates_none()
    test_aposmm_remove_internal_coordinates_no_fields()
    test_aposmm_add_internal_coordinates_none_or_empty()
    test_aposmm_add_internal_coordinates_missing_x()
    test_aposmm_add_internal_coordinates_with_internal_vocs_fields()
    test_aposmm_internal_slot_in_data_with_id()
    test_aposmm_periodic_vocs()
