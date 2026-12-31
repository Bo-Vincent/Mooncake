import pickle

import pytest

from mooncake.reshard.weight import (
    bind_logical_transfer_plan,
    plan_placement_transfer_to_local_target,
)
from .helpers import (
    TARGET_PARTICIPANT_ID,
    source_binding,
    source_placement,
    target_binding,
    target_placement,
)


def _bind(logical, generation):
    source = source_binding(address=generation * 0x10000, generation=generation)
    return bind_logical_transfer_plan(
        logical, (target_binding(),), source_bindings=(source,)
    )


def test_static_template_once_and_fresh_bindings(tmp_path, monkeypatch):
    monkeypatch.setenv("MC_RESHARD_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.delenv("MC_RESHARD_TRANSFER_TEMPLATE_CACHE_ENABLED", raising=False)
    logical = plan_placement_transfer_to_local_target(
        source_placement(), target_placement(), TARGET_PARTICIPANT_ID
    )
    for generation in (3, 4):
        plan = _bind(logical, generation)
        data = pickle.dumps(plan, protocol=5)
        assert len(list(tmp_path.glob("*.plan"))) == 1
        assert b"TransferRegion" not in data
        restored = pickle.loads(data)
        assert restored == plan
        assert restored.operations[0].source.address == generation * 0x10000
        assert restored.operations[0].source.lease_generation == generation


def _logical():
    return plan_placement_transfer_to_local_target(
        source_placement(), target_placement(), TARGET_PARTICIPANT_ID
    )


def test_restarted_receiver_reloads_and_checks_content(tmp_path, monkeypatch):
    from mooncake.reshard.weight._planner.template_wire import _load_file

    monkeypatch.setenv("MC_RESHARD_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setenv("MC_RESHARD_TRANSFER_TEMPLATE_CACHE_ENABLED", "1")
    data = pickle.dumps(_bind(_logical(), 3))
    (path,) = tmp_path.glob("*.plan")
    assert pickle.loads(data).operations[0].source.address == 3 * 0x10000
    _load_file.cache_clear()
    assert pickle.loads(data).operations[0].source.address == 3 * 0x10000
    _load_file.cache_clear()
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="digest mismatch"):
        pickle.loads(data)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        pickle.loads(data)


def test_full_round_remains_self_contained(tmp_path, monkeypatch):
    monkeypatch.setenv("MC_RESHARD_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setenv("MC_RESHARD_TRANSFER_TEMPLATE_CACHE_ENABLED", "0")
    logical = _logical()
    regular = _bind(logical, 3)
    data = pickle.dumps(regular)
    assert not list(tmp_path.iterdir())
    monkeypatch.delenv("MC_RESHARD_TEMPLATE_DIR")
    monkeypatch.setenv("MC_RESHARD_TRANSFER_TEMPLATE_CACHE_ENABLED", "1")
    assert pickle.loads(data) == _bind(logical, 3)
    assert pickle.loads(pickle.dumps(_bind(logical, 3))) == regular


def test_template_snapshot_rejects_stale_round(tmp_path, monkeypatch):
    from dataclasses import replace
    from mooncake.reshard.weight._planner.template_wire import restore_round

    monkeypatch.setenv("MC_RESHARD_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setenv("MC_RESHARD_TRANSFER_TEMPLATE_CACHE_ENABLED", "1")
    state, _ = _bind(_logical(), 3)._template_round
    restore_round(state)
    wrong = replace(state.sources[0], placement_digest="0" * 64)
    with pytest.raises(ValueError, match="digest"):
        restore_round(state._replace(sources=(wrong,)))


def test_template_does_not_pin_runtime_owner(tmp_path, monkeypatch):
    import gc
    import weakref
    from dataclasses import replace

    class Owner:
        pass

    monkeypatch.setenv("MC_RESHARD_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setenv("MC_RESHARD_TRANSFER_TEMPLATE_CACHE_ENABLED", "1")
    owner = Owner()
    ref = weakref.ref(owner)
    current = source_binding()
    current = replace(current, fragments=(replace(current.fragments[0], owner=owner),))
    plan = bind_logical_transfer_plan(
        _logical(), (target_binding(),), source_bindings=(current,)
    )
    del owner, current
    gc.collect()
    assert ref() is None
    assert pickle.loads(pickle.dumps(plan)) == plan


def test_ray_template_has_one_publication_and_one_load_per_worker(monkeypatch):
    import sys
    from types import SimpleNamespace
    from mooncake.reshard.weight._planner.template_wire import _load_ray

    objects = {}
    loads = []

    def put(logical):
        reference = len(objects)
        objects[reference] = pickle.dumps(logical)
        return reference

    def get(reference):
        loads.append(reference)
        return pickle.loads(objects[reference])

    ray = SimpleNamespace(
        is_initialized=lambda: True,
        get_runtime_context=lambda: SimpleNamespace(get_job_id=lambda: "job"),
        put=put,
        get=get,
    )
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.delenv("MC_RESHARD_TEMPLATE_DIR", raising=False)
    monkeypatch.setenv("MC_RESHARD_TRANSFER_TEMPLATE_CACHE_ENABLED", "1")
    _load_ray.cache_clear()
    try:
        logical = _logical()
        for generation in (3, 4):
            plan = _bind(logical, generation)
            assert pickle.loads(pickle.dumps(plan)) == plan
        assert len(objects) == 1
        assert loads == [0]
        _load_ray.cache_clear()
        assert (
            pickle.loads(pickle.dumps(_bind(logical, 5)))
            .operations[0]
            .source.lease_generation
            == 5
        )
        assert loads == [0, 0]
        assert len(objects) == 1
    finally:
        _load_ray.cache_clear()


def test_store_template_only(monkeypatch):
    from mooncake.reshard.weight import template_store

    monkeypatch.setenv("MC_RESHARD_TRANSFER_TEMPLATE_CACHE_ENABLED", "1")

    class Store(dict):
        def put(self, key, value):
            self[key] = value
            return 0

    store = Store()
    logical = _logical()
    with template_store(store):
        for generation in (3, 4):
            data = pickle.dumps(_bind(logical, generation))
            assert (
                pickle.loads(data).operations[0].source.address == generation * 0x10000
            )
    assert len(store) == 1
    with pytest.raises(ValueError, match="template store"):
        pickle.loads(data)
    with template_store(store):
        assert pickle.loads(data).operations[0].source.address == 4 * 0x10000
    key = next(iter(store))
    store.clear()
    with (
        template_store(store),
        pytest.raises(ValueError, match="missing transfer template"),
    ):
        pickle.loads(data)
    store[key] = b"bad"
    with template_store(store), pytest.raises(ValueError, match="digest mismatch"):
        pickle.loads(data)
