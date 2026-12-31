import pickle
from dataclasses import replace

import pytest

from mooncake.reshard.weight import (
    SplitAxis,
    TensorDescriptor,
    template_store,
    bind_logical_transfer_plan,
    plan_placement_transfer,
)
from mooncake.reshard.weight._planner import template_wire
from mooncake.reshard.weight.te import (
    MooncakeTransferEngineReader,
    MooncakeTransferEngineSink,
)

from .helpers import (
    FakeTransferEngine,
    execute_reader,
    execute_sink,
    manifests,
    registration_leases,
)


@pytest.mark.parametrize("read", [False, True])
@pytest.mark.parametrize("source_tp,target_tp", [(2, 4), (4, 2)])
def test_executor_local_preserves_column_slices(
    tmp_path, monkeypatch, read, source_tp, target_tp
):
    tensor = TensorDescriptor(
        "w", (64, 64), "uint8", 1, (1,), "packed", (SplitAxis("tp", 1),)
    )
    source = manifests(source_tp, "source", 0x100000, tensor=tensor)
    target = manifests(target_tp, "target", 0x800000, tensor=tensor)
    logical = plan_placement_transfer(source.placement, target.placement)
    switch = "MC_RESHARD_TRANSFER_TEMPLATE_CACHE_ENABLED"
    monkeypatch.setenv("MC_RESHARD_TEMPLATE_DIR", str(tmp_path))

    def submit():
        plan = bind_logical_transfer_plan(
            logical, target.bindings, source_bindings=source.bindings
        )
        received = pickle.loads(pickle.dumps(plan))
        engine = FakeTransferEngine()
        if read:
            execute_reader(
                MooncakeTransferEngineReader(engine),
                received,
                source,
                target,
                target_binding_index=1,
                source_registrations=registration_leases(source),
            )
        else:
            execute_sink(
                MooncakeTransferEngineSink(engine),
                received,
                source,
                target,
                source_binding_index=1,
                target_registrations=registration_leases(target),
            )
        return engine.calls

    monkeypatch.setenv(switch, "0")
    expected = submit()
    assert expected
    monkeypatch.delenv(switch)
    full = template_wire._load_file.cache_info()
    assert submit() == expected
    assert template_wire._load_file.cache_info() == full
    first = template_wire._load_local.cache_info()
    assert submit() == expected
    assert template_wire._load_local.cache_info().hits > first.hits
    assert template_wire._load_file.cache_info() == full

    class Store(dict):
        def put(self, key, value):
            self[key] = value
            return 0

    store = Store()
    with template_store(store):
        assert submit() == expected
        assert len(store) == source_tp + target_tp + 2
        store.clear()
        assert submit() == expected
        assert not store
    assert template_wire._load_file.cache_info() == full


@pytest.fixture
def shared_plan(tmp_path, monkeypatch):
    monkeypatch.setenv("MC_RESHARD_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setenv("MC_RESHARD_TRANSFER_TEMPLATE_CACHE_ENABLED", "1")
    source = manifests(2, "source", 0x100000)
    target = manifests(1, "target", 0x800000)
    logical = plan_placement_transfer(source.placement, target.placement)
    plan = bind_logical_transfer_plan(
        logical, target.bindings, source_bindings=source.bindings
    )
    return source, target, plan


def test_explicit_global_inspection_and_forwarding(shared_plan):
    _, _, plan = shared_plan
    before = template_wire._load_file.cache_info()
    received = pickle.loads(pickle.dumps(plan))
    forwarded = pickle.loads(pickle.dumps(received))
    assert template_wire._load_file.cache_info() == before
    assert replace(forwarded) == plan
    assert forwarded.operations == plan.operations
    assert pickle.loads(pickle.dumps({plan: 1}))[plan] == 1
    assert forwarded.total_bytes == plan.total_bytes
    assert forwarded.source_executors == plan.source_executors
    assert template_wire._load_file.cache_info().misses == before.misses + 1


def test_corrupt_local_slice_stops_before_submission(tmp_path, shared_plan):
    source, target, plan = shared_plan
    received = pickle.loads(pickle.dumps(plan))
    (index,) = tmp_path.glob("*.index")
    key = pickle.loads(index.read_bytes())["source", source.bindings[0].participant_id]
    (tmp_path / (key + ".part")).write_bytes(b"broken")
    engine = FakeTransferEngine()
    with pytest.raises(ValueError, match="digest mismatch"):
        execute_sink(
            MooncakeTransferEngineSink(engine),
            received,
            source,
            target,
            source_binding_index=0,
            target_registrations=registration_leases(target),
        )
    assert not engine.calls


def test_disable_after_restore_bypasses_index(tmp_path, monkeypatch, shared_plan):
    source, target, plan = shared_plan
    received = pickle.loads(pickle.dumps(plan))
    monkeypatch.setenv("MC_RESHARD_TRANSFER_TEMPLATE_CACHE_ENABLED", "0")
    (index,) = tmp_path.glob("*.index")
    index.unlink()
    engine = FakeTransferEngine()
    execute_sink(
        MooncakeTransferEngineSink(engine),
        received,
        source,
        target,
        source_binding_index=0,
        target_registrations=registration_leases(target),
    )
    assert engine.calls


def test_custom_region_uses_standard_binding(monkeypatch):
    monkeypatch.delenv("MC_RESHARD_TRANSFER_TEMPLATE_CACHE_ENABLED", raising=False)
    source = manifests(2, "source", 0x100000)
    target = manifests(1, "target", 0x800000)
    logical = plan_placement_transfer(source.placement, target.placement)
    first, *rest = logical.operations

    class DerivedRegion(type(first)):
        pass

    custom = replace(logical, operations=(DerivedRegion(**vars(first)), *rest))
    plan = bind_logical_transfer_plan(
        custom, target.bindings, source_bindings=source.bindings
    )
    assert plan.total_bytes == logical.total_bytes
    assert not hasattr(plan, "_template_round")
