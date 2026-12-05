"""Teacher routing — the "policy-space merge" at the heart of MOPD.

The paper integrates capabilities **in policy space, not weight space**: each
student rollout is dispatched to exactly *one* frozen domain teacher according
to the prompt's domain (Sec. 3.1 / 3.3). There is no weighted mixing of
teacher signals — routing is the whole aggregation mechanism.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .data import Sample


@dataclass
class RoutedRequest:
    """A rollout paired with its dispatched teacher domain."""

    sample: Sample
    domain: str


class TeacherRouter:
    """Maps samples/rollouts to their domain teacher.

    Args:
        teachers: mapping ``domain -> teacher handle``. The handle is whatever
            the caller uses to score a trajectory (e.g. a
            :class:`mopd.teacher_service.TeacherScorer`).
    """

    def __init__(self, teachers: Dict[str, object]):
        if not teachers:
            raise ValueError("TeacherRouter needs at least one domain teacher")
        self.teachers: Dict[str, object] = dict(teachers)

    @property
    def domains(self) -> List[str]:
        return list(self.teachers.keys())

    def route(self, sample: Sample) -> Tuple[str, object]:
        """Return ``(domain, teacher)`` for one sample; raises on unknown domain."""
        domain = sample.domain
        if domain not in self.teachers:
            raise KeyError(
                f"no teacher registered for domain {domain!r}; "
                f"known domains: {self.domains}"
            )
        return domain, self.teachers[domain]

    def route_batch(self, samples: Sequence[Sample]) -> List[RoutedRequest]:
        return [RoutedRequest(sample=s, domain=self.route(s)[0]) for s in samples]

    def assert_covers(self, samples: Sequence[Sample]) -> None:
        missing = sorted({s.domain for s in samples} - set(self.teachers))
        if missing:
            raise KeyError(f"samples reference domains without teachers: {missing}")