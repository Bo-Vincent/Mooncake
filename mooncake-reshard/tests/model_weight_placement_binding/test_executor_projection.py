"""A local projection must not weaken checks on the complete runtime round."""

import pickle
from dataclasses import replace

import pytest

from mooncake.reshard.weight import plan_placement_transfer
from mooncake.reshard.weight._planner.binding import bind_executor_template
from mooncake.reshard.weight._planner.executor_template import ExecutorTemplate, project
from model_weight_te.helpers import manifests


def test_source_projection_checks_bindings_outside_its_operations():
    sources = manifests(2, "source", 0x10000)
    targets = manifests(1, "target", 0x40000)
    logical = plan_placement_transfer(sources.placement, targets.placement)
    part = next(
        p
        for p in project(logical)
        if p.side == "source" and p.participant_id == sources.bindings[0].participant_id
    )
    template = ExecutorTemplate(
        **vars(part),
        source_placement=sources.placement,
        target_placement=targets.placement,
    )
    local = bind_executor_template(template, sources.bindings, targets.bindings)
    assert local.total_bytes * 2 == logical.total_bytes
    with pytest.raises(TypeError, match="cannot be redistributed"):
        pickle.dumps(local)

    first, other = sources.bindings
    with pytest.raises(ValueError, match="global binding participants"):
        bind_executor_template(template, (first,), targets.bindings)

    # The omitted source points at a target allocation in the same address space.
    target = targets.bindings[0]
    overlap = replace(
        other.fragments[0],
        worker_id=target.fragments[0].worker_id,
        device=target.fragments[0].device,
        address=target.fragments[0].address,
        storage_address=target.fragments[0].storage_address,
    )
    other = replace(other, instance_id=target.instance_id, fragments=(overlap,))
    with pytest.raises(
        ValueError, match="source and target runtime storage allocations overlap"
    ):
        bind_executor_template(template, (first, other), targets.bindings)


def test_source_projection_rejects_a_different_transfer_order():
    sources = manifests(1, "source", 0x10000)
    targets = manifests(2, "target", 0x40000)
    logical = plan_placement_transfer(sources.placement, targets.placement)
    part = next(p for p in project(logical) if p.side == "source")
    template = ExecutorTemplate(
        **vars(part),
        source_placement=sources.placement,
        target_placement=targets.placement,
    )
    local = bind_executor_template(template, sources.bindings, targets.bindings)
    assert len(local.operations) == 2
    with pytest.raises(ValueError, match="region differs from template"):
        replace(local, operations=local.operations[::-1])
