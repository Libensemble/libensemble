"""Test for QueueGenerator / QueueService

Uses QueueService to spin up libE in a thread with a trivial doubler sim,
submits N work items, drains results, shuts down, joins.


Run with:
    python test_queue_gen.py
"""

# Do not change these lines - they are parsed by run-tests.sh
# TESTSUITE_COMMS: local
# TESTSUITE_NPROCS: 4

import math
import time

import numpy as np
from gest_api.vocs import VOCS

from libensemble.gen_classes.queue_gen import QueueService
from libensemble.specs import ExitCriteria, LibeSpecs, SimSpecs

NWORKERS = 4
N_SUBMITS = 10


def doubler_sim(InputArray, _, sim_specs):
    """Trivial sim: returns 2*x. Sleeps a bit to mimic real work."""
    time.sleep(0.5)
    out = np.zeros(1, dtype=sim_specs["out"])
    out["y"] = 2.0 * InputArray["x"][0]
    return out


def main():
    vocs = VOCS(variables={"x": [-100.0, 100.0]}, objectives={"y": "MINIMIZE"})
    sim_specs = SimSpecs(sim_f=doubler_sim, inputs=["x"], outputs=[("y", float)])
    libE_specs = LibeSpecs(nworkers=NWORKERS, service_mode=True)
    exit_criteria = ExitCriteria(sim_max=N_SUBMITS)

    service = QueueService(vocs, sim_specs, libE_specs, exit_criteria)
    service.start()
    print(f"libE thread started ({NWORKERS} workers)")

    # Submit work without a shutdown sentinel: sim_max must stop the service.
    try:
        for i in range(N_SUBMITS):
            service.submit({"x": float(i)})
        print(f"submitted {N_SUBMITS} items")

        results = service.collect_results(N_SUBMITS, timeout=60)
        print(f"\ncollected {len(results)}/{N_SUBMITS}")
        service.join(timeout=10)
        assert not service.is_alive(), "libE did not stop at sim_max"
        assert len(results) == N_SUBMITS
        assert all(math.isclose(r["y"], 2 * r["x"]) for r in results)
        print("PASS")
    finally:
        if service.is_alive():
            service.shutdown()
            service.join(timeout=10)


if __name__ == "__main__":
    main()
