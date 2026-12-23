.. _datastruct-exit-criteria:

Exit Criteria
=============

The following criteria (or termination tests) can be used to configure when to stop a workflow.
For ``Ensemble``, pass them directly to ``Ensemble.run()``, for example
``ensemble.run(sim_max=100)`` or ``ensemble.run(sim_max=100, wallclock_max=3600)``.
Criteria apply only to that call and must be supplied again on subsequent calls.
A call without criteria relies on another termination mechanism, such as explicit
generator completion or an external stop. An empty ``suggest()`` result alone does
not necessarily end the run.
The standalone ``exit_criteria`` constructor parameter and ``Ensemble.exit_criteria``
property were removed in libEnsemble 2.0.

For the lower-level ``libE`` API, pass exit criteria as an ``ExitCriteria`` instance
or a dictionary.

.. autopydantic_model:: libensemble.specs.ExitCriteria
  :model-show-json: False
  :model-show-config-member: False
  :model-show-config-summary: False
  :model-show-validator-members: False
  :model-show-validator-summary: False
  :field-list-validators: False

.. seealso::
  From `test_persistent_aposmm_dfols.py`_.

  ..  literalinclude:: ../../libensemble/tests/regression_tests/test_persistent_aposmm_dfols.py
      :start-at: exit_criteria
      :end-before: end_exit_criteria_rst_tag

.. _test_persistent_aposmm_dfols.py: https://github.com/Libensemble/libensemble/blob/develop/libensemble/tests/regression_tests/test_persistent_aposmm_dfols.py
