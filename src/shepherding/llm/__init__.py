"""Optional model-provider boundary. No SDK, model weights or service is loaded."""
from typing import Protocol, Sequence
from shepherding.controllers.candidates import Candidate
from shepherding.observation import Observation


class ProposalBackend(Protocol):
    def propose(self, observation: Observation,
                allowed_candidates: Sequence[Candidate]) -> Sequence[Candidate]:
        """Propose within the offered authority; output still requires admission."""
        ...
