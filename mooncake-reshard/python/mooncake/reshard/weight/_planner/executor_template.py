"""Project checked operations without changing the original placement geometry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, cast

from ...contracts import ParticipantId, PlacementFragmentId, ResourceId, RevisionId
from ..manifest import PlacementFragment, WeightPlacementManifest
from .contracts import (
    LogicalTransferOperation,
    LogicalTransferPlan,
    PlacementExecutorPlan,
    PlanningLimits,
)


@dataclass(frozen=True)
class ExecutorSlice:
    side: str
    participant_id: ParticipantId
    source_digest: str
    target_digest: str
    planning_limits: PlanningLimits
    source_participants: frozenset[ParticipantId]
    target_participants: frozenset[ParticipantId]
    source_executors: tuple[PlacementExecutorPlan, ...]
    target_executors: tuple[PlacementExecutorPlan, ...]
    operations: tuple[LogicalTransferOperation, ...]
    _checked_layout: list[tuple[object, ...] | None] = field(
        default_factory=lambda: [], compare=False, repr=False
    )


@dataclass(frozen=True)
class ExecutorTemplate(ExecutorSlice):
    source_placement: WeightPlacementManifest = field(kw_only=True)
    target_placement: WeightPlacementManifest = field(kw_only=True)
    source_manifest_identity: None = field(default=None, init=False)

    @property
    def resource_id(self) -> ResourceId:
        return self.target_placement.resource_id

    @property
    def revision(self) -> RevisionId:
        return self.target_placement.revision


def project(logical: LogicalTransferPlan) -> Iterator[ExecutorSlice]:
    source = logical.source_placement
    assert source is not None
    sources = logical.source_executors
    targets = logical.target_executors
    source_ids = frozenset(e.participant_id for e in sources)
    target_ids = frozenset(e.participant_id for e in targets)

    def owners(
        executors: tuple[PlacementExecutorPlan, ...],
    ) -> dict[PlacementFragmentId, ParticipantId]:
        return {
            fid: e.participant_id for e in executors for fid in e.placement_fragment_ids
        }

    src, dst = owners(sources), owners(targets)
    for side, group in (("source", sources), ("target", targets)):
        for executor in group:
            indices = logical.operation_indices_for_executor(executor, side)
            operations = tuple(logical.operations[i] for i in indices)
            active_src = {
                src[cast(PlacementFragment, op.source).placement_fragment_id]
                for op in operations
            }
            active_dst = {dst[op.target.placement_fragment_id] for op in operations}
            yield ExecutorSlice(
                side,
                executor.participant_id,
                source.digest,
                logical.target_placement.digest,
                logical.planning_limits,
                source_ids,
                target_ids,
                tuple(e for e in sources if e.participant_id in active_src),
                tuple(e for e in targets if e.participant_id in active_dst),
                operations,
            )
