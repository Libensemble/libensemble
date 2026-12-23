import logging

import numpy.typing as npt

from libensemble.executors import Executor
from libensemble.libE import libE
from libensemble.specs import AllocSpecs, ExitCriteria, GenSpecs, LibeSpecs, SimSpecs
from libensemble.tools import save_libE_output
from libensemble.tools.parse_args import mpi_init
from libensemble.tools.parse_args import parse_args as parse_args_f
from libensemble.utils.misc import specs_dump

ATTR_ERR_MSG = 'Unable to load "{}". Is the function or submodule correctly named?'
ATTR_ERR_MSG = "\n" + 10 * "*" + ATTR_ERR_MSG + 10 * "*" + "\n"

NOTFOUND_ERR_MSG = 'Unable to load "{}". Is the package installed or the relative path correct?'
NOTFOUND_ERR_MSG = "\n" + 10 * "*" + NOTFOUND_ERR_MSG + 10 * "*" + "\n"

OVERWRITE_COMMS_WARN = "Cannot reset 'comms' if 'ensemble.libE_specs.comms' is already set."
CHANGED_COMMS_WARN = "New 'comms' method detected following initialization of Ensemble. Exiting."

CORRESPONDING_CLASSES = {
    "sim_specs": SimSpecs,
    "gen_specs": GenSpecs,
    "alloc_specs": AllocSpecs,
    "libE_specs": LibeSpecs,
}


class Ensemble:
    """
    The primary object for a libEnsemble workflow.
    Parses and validates settings and maintains output.

    .. dropdown:: Example
        :open:

        .. code-block:: python
            :linenos:

            from gest_api.vocs import VOCS

            from libensemble import Ensemble
            from libensemble.gen_classes.sampling import UniformSample
            from libensemble.sim_funcs.simple_sim import norm_eval
            from libensemble.specs import GenSpecs, SimSpecs

            ensemble = Ensemble(parse_args=True)

            ensemble.sim_specs = SimSpecs(
                sim_f=norm_eval,
                inputs=["x"],
                outputs=[("f", float)],
            )

            vocs = VOCS(
                variables={"x": [-3, 3]},
                objectives={"f": "EXPLORE"},
            )

            generator = UniformSample(vocs=vocs)

            ensemble.gen_specs = GenSpecs(
                generator=generator,
                batch_size=50,
            )

            if __name__ == "__main__":
                ensemble.run(sim_max=100)
                ensemble.save_output(__file__)

    Configure by:

    .. dropdown:: Option 1: Providing parameters on instantiation

        .. code-block:: python
            :linenos:

            from libensemble import Ensemble
            from libensemble.specs import SimSpecs
            from my_simulator import sim_find_energy

            sim_specs = SimSpecs(
                sim_f=sim_find_energy,
                inputs=["x"],
                outputs=[("y", float)],
            )

            ensemble = Ensemble(sim_specs=sim_specs)

    .. dropdown:: Option 2: Assigning parameters to an instance

        .. code-block:: python
            :linenos:

            from libensemble import Ensemble
            from libensemble.specs import SimSpecs
            from my_simulator import sim_find_energy

            sim_specs = SimSpecs(
                sim_f=sim_find_energy,
                inputs=["x"],
                outputs=[("y", float)],
            )

            ensemble = Ensemble()
            ensemble.sim_specs = sim_specs


    Parameters
    ----------

    sim_specs: SimSpecs

        Specifications for the simulator function.

    gen_specs: GenSpecs, Optional

        Specifications for the generator.

    libE_specs: LibeSpecs, Optional

        Specifications for libEnsemble.

    alloc_specs: AllocSpecs, Optional

        Specifications for the allocation function.

    persis_info: :obj:`dict`, Optional

        Persistent information to be passed between user function instances
        :doc:`(example)<data_structures/persis_info>`

    executor: Executor, Optional

        libEnsemble Executor instance for use within simulator functions or generators.

    H0: `NumPy structured array <https://numpy.org/doc/stable/user/basics.rec.html>`_, Optional

        A libEnsemble history to be prepended to this run's history
        :ref:`(example)<funcguides-history>`.

    parse_args: bool, Optional

        Read ``nworkers``, ``comms``, and other arguments from the command-line. For MPI, calculate ``nworkers``
        and set the ``is_manager`` Boolean attribute on MPI rank 0. See the :meth:`parse_args<tools.parse_args>`
        docs for more information.

    """

    def __init__(
        self,
        sim_specs: SimSpecs = SimSpecs(),
        gen_specs: GenSpecs = GenSpecs(),
        *,
        libE_specs: LibeSpecs = LibeSpecs(),
        alloc_specs: AllocSpecs = AllocSpecs(),
        persis_info: dict = {},
        executor: Executor | None = None,
        H0: npt.NDArray | None = None,
        parse_args: bool = False,
    ):
        self.sim_specs = sim_specs
        self.gen_specs = gen_specs
        self._libE_specs: LibeSpecs = libE_specs
        self.alloc_specs = alloc_specs
        self.persis_info = persis_info
        self.executor = executor
        self.H0 = H0
        self._util_logger = logging.getLogger(__name__)
        self._nworkers = 0
        self.is_manager = False
        self.parsed = False
        self._known_comms: str = ""
        self._has_run_n_evals = False

        if parse_args:
            self._parse_args()
            self.parsed = True

        if self._libE_specs:
            self._known_comms = getattr(self._libE_specs, "comms", "")

        if self._gc_only:
            self.is_manager = True
        elif self._known_comms == "local":
            self.is_manager = True
            if not self.nworkers:
                raise ValueError("nworkers must be specified if comms is 'local'")

        elif self._known_comms == "mpi" and not parse_args and self._libE_specs:
            # Set internal _nworkers - not libE_specs (avoid "nworkers will be ignored" warning)
            self._nworkers, self.is_manager = mpi_init(getattr(self._libE_specs, "mpi_comm", None))

    @property
    def _gc_only(self) -> bool:
        return bool(getattr(self.sim_specs, "globus_compute_endpoint", None))

    def _parse_args(self) -> tuple[int, bool, LibeSpecs]:
        # Set internal _nworkers - not libE_specs (avoid "nworkers will be ignored" warning)
        if self._gc_only:
            parsed = parse_args_f(globus_compute=True, nworkers=self._libE_specs.nworkers)
        else:
            parsed = parse_args_f()
        self._nworkers, self.is_manager, libE_specs_parsed, self.extra_args = parsed

        if not self._libE_specs:
            self._libE_specs = LibeSpecs(**libE_specs_parsed)
        else:
            self._libE_specs.__dict__.update(**libE_specs_parsed)

        return self.nworkers, self.is_manager, self._libE_specs

    def ready(self) -> tuple[bool, list[str]]:
        """Verify that all necessary data has been provided before calling ``run()``.

        Performs a pre-flight check on the ensemble configuration, covering:

        - A simulation callable (``sim_f`` or ``simulator``) is set on ``sim_specs``.
        - Workers are available (``nworkers > 0`` for local/threads comms,
          or MPI comms is set, which infers workers from the MPI communicator).
        - If both ``gen_specs`` and ``sim_specs`` use the classic field-name interface,
          the generator output field names are a superset of the simulator input field names.

        Stopping criteria are supplied to ``run()`` and are not checked here.

        Returns
        -------
        tuple[bool, list[str]]
            A 2-tuple of ``(is_ready, issues)``.
            ``is_ready`` is ``True`` when all checks pass.
            ``issues`` is a list of human-readable strings describing each problem found;
            it is empty when ``is_ready`` is ``True``.

        Example
        -------
        .. code-block:: python

            ok, issues = ensemble.ready()
            if not ok:
                for issue in issues:
                    print(f"  - {issue}")
        """
        issues: list[str] = []

        # --- sim_specs: a callable must be set ---
        sim_callable = getattr(self.sim_specs, "sim_f", None) or getattr(self.sim_specs, "simulator", None)
        if not sim_callable:
            issues.append(
                "sim_specs is missing a callable: set 'sim_f' (a function) or 'simulator' (a gest-api object)."
            )

        # --- workers: must be determinable ---
        comms = getattr(self._libE_specs, "comms", "mpi")
        if not self._gc_only and comms in ("local", "threads") and not self.nworkers:
            issues.append(
                f"libE_specs.comms is '{comms}' but 'nworkers' is not set. "
                "Set 'libE_specs.nworkers' or pass '--nworkers N' on the command line."
            )
        # For 'mpi', worker count is derived from the MPI communicator at runtime; no check needed here.

        # --- cross-spec field consistency (classic interface only) ---
        gen_outputs = [f[0] for f in (getattr(self.gen_specs, "outputs", None) or [])]
        sim_inputs = getattr(self.sim_specs, "inputs", None) or []
        if gen_outputs and sim_inputs:
            missing = [field for field in sim_inputs if field not in gen_outputs]
            if missing:
                issues.append(
                    f"sim_specs.inputs requests field(s) {missing} that are not produced "
                    f"by gen_specs.outputs {gen_outputs}. Check that field names match."
                )

        return not issues, issues

    @property
    def libE_specs(self) -> LibeSpecs:
        return self._libE_specs

    @libE_specs.setter
    def libE_specs(self, new_specs):
        # Respect everything if libE_specs isn't set
        if not hasattr(self, "_libE_specs") or not self._libE_specs:
            self._libE_specs = new_specs
            return

        # Cast new libE_specs temporarily to dict
        if new_specs.comms != "mpi" and new_specs.comms != self._libE_specs.comms:  # passing in a non-default comms
            raise ValueError(OVERWRITE_COMMS_WARN)
        platform_specs_set = False
        if new_specs.platform_specs != {}:  # bugginess across Pydantic versions for recursively casting to dict
            platform_specs_set = True
            platform_specs = new_specs.platform_specs
        new_specs = specs_dump(new_specs, exclude_none=True, exclude_defaults=True)
        if platform_specs_set:
            new_specs["platform_specs"] = specs_dump(platform_specs, exclude_none=True)

        # Unset "comms" if we already have a libE_specs that contains that field, that came from parse_args
        if new_specs.get("comms") and hasattr(self._libE_specs, "comms"):
            raise ValueError(OVERWRITE_COMMS_WARN)

        self._libE_specs.__dict__.update(**new_specs)

    @property
    def exit_criteria(self):
        raise AttributeError("Ensemble.exit_criteria has been removed; pass stopping criteria to run() instead")

    @exit_criteria.setter
    def exit_criteria(self, value):
        raise AttributeError("Ensemble.exit_criteria has been removed; pass stopping criteria to run() instead")

    def reset(self) -> None:
        """Reset the ensemble state to allow a fresh, independent run.

        Clears the accumulated history (``H0``) and ``persis_info`` so that
        the next ``run()`` call starts from a clean slate — as if no
        previous run had occurred.

        Use this between two calls to ``run()`` when you want **independent**
        runs rather than the default history-chaining behaviour::

            ens.run(sim_max=10)   # first independent run
            ens.reset()           # clear accumulated history
            ens.run(sim_max=20)   # second independent run, H0 is empty again
        """
        self.H0 = None
        self.persis_info = {}

    def _refresh_executor(self):
        Executor.executor = self.executor or Executor.executor

    def run(
        self,
        sim_max: int | None = None,
        gen_max: int | None = None,
        wallclock_max: float | None = None,
        stop_val: tuple[str, float] | None = None,
    ) -> tuple[npt.NDArray, dict, int]:
        """
        Initializes libEnsemble.

        Stopping criteria apply only to this call; specify them again on subsequent
        calls. Without criteria, termination relies on another mechanism such as
        generator exhaustion or an external stop.

        Parameters
        ----------
        sim_max: int, Optional
            Maximum number of new simulation evaluations for this run.
        gen_max: int, Optional
            Maximum number of new points generated for this run.
        wallclock_max: float, Optional
            Wallclock timeout in seconds for this run.
        stop_val: tuple[str, float], Optional
            Stop criterion ``(field, value)`` for this run.

        .. dropdown:: MPI/comms Notes

            Manager--worker intercommunications are parsed from the ``comms`` key of
            :ref:`libE_specs<datastruct-libe-specs>`. An MPI runtime is assumed by default
            if ``-n N`` wasn't specified on the command-line or ``comms="local"`` in ``libE_specs``.

            If a MPI communicator was provided in ``libE_specs``, then each ``.run()`` call
            will initiate on a **duplicate** of that communicator.
            Otherwise, a duplicate of ``COMM_WORLD`` will be used.

        .. dropdown:: Substeps / multi-step usage

            Pass exit-criteria kwargs to run a subset of an ensemble at a time.
            The ensemble history (``H0``) is automatically chained across calls::

                ensemble = Ensemble(...)
                ensemble.sim_specs = SimSpecs(...)
                ensemble.gen_specs = GenSpecs(...)

                # Run in three substeps
                ensemble.run(sim_max=30)
                # ... adjust generator hyperparameters ...
                ensemble.run(sim_max=30)
                ensemble.run(sim_max=40)

            From the second call onward, ``libE_specs.final_gen_send`` and
            ``libE_specs.reuse_output_dir`` are automatically set to ``True``
            to support persistent generators across substep runs.

        Returns
        -------

        H: NumPy structured array

            History array storing rows for each point.
            :ref:`(example)<funcguides-history>`

        persis_info: :obj:`dict`

            Final state of persistent information
            :doc:`(example)<data_structures/persis_info>`

        exit_flag: :obj:`int`

            Flag containing final task status

            .. code-block::

                0 = No errors
                1 = Exception occurred
                2 = Manager timed out and ended simulation
                3 = Current process is not in libEnsemble MPI communicator
        """

        self._refresh_executor()
        if self._libE_specs and getattr(self._libE_specs, "comms", "") != self._known_comms:
            raise ValueError(CHANGED_COMMS_WARN)

        assert self._libE_specs is not None

        effective_exit = ExitCriteria(sim_max=sim_max, gen_max=gen_max, wallclock_max=wallclock_max, stop_val=stop_val)

        # Only activate final_gen_send/reuse_output_dir for substep (multi-call) runs,
        # i.e. when a prior run() call has already occurred. A single-call run never
        # needs to chain history back to a persistent generator at shutdown.
        if self._has_run_n_evals:
            self._libE_specs.final_gen_send = True
            self._libE_specs.reuse_output_dir = True

        self.H, self.persis_info, self.flag = libE(
            self.sim_specs,
            self.gen_specs,
            effective_exit,
            persis_info=self.persis_info,
            alloc_specs=self.alloc_specs,
            libE_specs=self._libE_specs,
            H0=self.H0,
        )

        # Chain history for next call
        self.H0 = self.H
        self._has_run_n_evals = True

        return self.H, self.persis_info, self.flag

    @property
    def nworkers(self):
        if self._gc_only:
            return self._libE_specs.nworkers or 1
        return self._nworkers or self._libE_specs.nworkers

    @nworkers.setter
    def nworkers(self, value):
        self._nworkers = value
        if self._libE_specs:
            self._libE_specs.nworkers = value

    def save_output(self, basename: str, append_attrs: bool = True) -> str | None:
        """
        Writes out History array and persis_info to files.
        If using a ``workflow_dir_path`` in ``libE_specs``, will place the files in that directory.

        The basename is reduced to its filename stem. A leading ``test_`` is removed to
        preserve the calling-script convention, while occurrences elsewhere are retained.
        If ``append_attrs`` is true, run attributes are appended to the stem.

        Returns the History filename on the manager and ``None`` on other ranks.
        """
        if self.is_manager:
            if getattr(self.libE_specs, "workflow_dir_path", False):
                return save_libE_output(
                    self.H,
                    self.persis_info,
                    basename,
                    self.nworkers,
                    dest_path=self.libE_specs.workflow_dir_path,
                    append_attrs=append_attrs,
                )
            return save_libE_output(self.H, self.persis_info, basename, self.nworkers, append_attrs=append_attrs)
        return None
