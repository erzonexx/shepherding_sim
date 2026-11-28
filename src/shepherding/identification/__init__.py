"""Online identification boundary; estimators are a later research deliverable."""
from typing import Mapping, Protocol
from control_types import ControlDecision
from shepherding.observation import Observation


class BehaviorEstimator(Protocol):
    def update(self, previous: Observation, action: ControlDecision,
               current: Observation) -> Mapping[str, object]:
        """Return estimated parameters and uncertainty from observable transitions."""
        ...
