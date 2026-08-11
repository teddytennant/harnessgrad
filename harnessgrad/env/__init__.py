"""Environment layer: the capability contract, the honesty check, and the adapters.

`harnessgrad.env.mock` is a fixture and is not re-exported here, so importing this
package does not drag a test double into a real run.
"""

from harnessgrad.env.capabilities import (
    AttestedEnvironment,
    CapabilityError,
    attest,
    audit_attributions,
    best_available_method,
    capability_summary,
    permitted_methods,
    require_attributions_honest,
    require_method,
    supports_intervention,
)
from harnessgrad.env.conformance import (
    DEFAULT_TASK_SAMPLE,
    AdapterHonestyError,
    HonestyCheck,
    HonestyReport,
    HonestyStatus,
    SuiteHonestyReport,
    TaskBaseline,
    check_adapter_honesty,
    check_adapter_honesty_across_tasks,
    run_adapter_honesty_check,
    select_check_tasks,
)

__all__ = [
    "DEFAULT_TASK_SAMPLE",
    "AdapterHonestyError",
    "AttestedEnvironment",
    "CapabilityError",
    "HonestyCheck",
    "HonestyReport",
    "HonestyStatus",
    "SuiteHonestyReport",
    "TaskBaseline",
    "attest",
    "audit_attributions",
    "best_available_method",
    "capability_summary",
    "check_adapter_honesty",
    "check_adapter_honesty_across_tasks",
    "permitted_methods",
    "require_attributions_honest",
    "require_method",
    "run_adapter_honesty_check",
    "select_check_tasks",
    "supports_intervention",
]
