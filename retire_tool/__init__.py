"""本地推理版本下线工具 (local inference version retirement tool).

Package layout
--------------
``model``    : domain types (instances, cold-start stats, per-type throughput, traffic)
``stats``    : execution-record aggregation + the bundled real tiny local model
``planner``  : constraint-safe retirement ordering
``journal``  : append-only JSONL event log
``runtime``  : discrete-event decommission orchestrator (drain / faults / reversibility)
``replay``   : event replay and plan-vs-actual reconciliation
``scenario`` : declarative fault-drill scenarios and the canonical demo
``cli``      : command line interface

The package is stdlib-only and works with Python 3.9+.
"""

from .model import (
    ColdStartStats,
    FleetSpec,
    InstanceStats,
    ThroughputStat,
    TrafficProfile,
    load_fleet,
    fleet_from_dict,
)
from .planner import (
    PlanOptions,
    RetirementPlan,
    plan_retirement,
    verify_plan,
)
from .journal import EventJournal, Event
from .replay import ReconciliationReport, reconcile, replay_events
from .scenario import ScenarioConfig, run_scenario, build_demo_scenario

__version__ = "1.0.0"

__all__ = [
    "ColdStartStats",
    "FleetSpec",
    "InstanceStats",
    "ThroughputStat",
    "TrafficProfile",
    "load_fleet",
    "fleet_from_dict",
    "PlanOptions",
    "RetirementPlan",
    "plan_retirement",
    "verify_plan",
    "EventJournal",
    "Event",
    "ReconciliationReport",
    "reconcile",
    "replay_events",
    "ScenarioConfig",
    "run_scenario",
    "build_demo_scenario",
    "__version__",
]
