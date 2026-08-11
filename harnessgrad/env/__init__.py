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
    AdapterHonestyError,
    HonestyCheck,
    HonestyReport,
    HonestyStatus,
    check_adapter_honesty,
    run_adapter_honesty_check,
)

__all__ = [
    "AdapterHonestyError",
    "AttestedEnvironment",
    "CapabilityError",
    "HonestyCheck",
    "HonestyReport",
    "HonestyStatus",
    "attest",
    "audit_attributions",
    "best_available_method",
    "capability_summary",
    "check_adapter_honesty",
    "permitted_methods",
    "require_attributions_honest",
    "require_method",
    "run_adapter_honesty_check",
    "supports_intervention",
]
