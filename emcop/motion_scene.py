from __future__ import annotations

from dataclasses import dataclass
from emcop.tracking import TrackedMotionRuntime


@dataclass
class CorrectedMotionScene:
    local: TrackedMotionRuntime
    all_on: TrackedMotionRuntime
    policy: TrackedMotionRuntime

    @property
    def runtimes(self) -> dict[str, TrackedMotionRuntime]:
        return {"local": self.local, "all_on": self.all_on, "policy": self.policy}
