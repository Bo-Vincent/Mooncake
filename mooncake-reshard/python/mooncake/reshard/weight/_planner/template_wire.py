"""Separate an immutable live-placement template from per-round bindings."""

from __future__ import annotations

import hashlib
import os
import pickle
import sys
import tempfile
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any, Generator, NamedTuple, SupportsIndex

from ...contracts import ParticipantId
from ..manifest import WeightRuntimeBindingManifest, WeightPlacementManifest
from .._template import template_cache_enabled
from .attestation import RuntimeBindingEvidence
from .bound_contracts import TransferPlan
from .contracts import LogicalTransferPlan
from .executor_template import ExecutorSlice, ExecutorTemplate, project

_publish_lock = threading.RLock()


class _StoreRoot:
    def __init__(self, client: Any):
        self.client = client


_store: ContextVar[_StoreRoot | None] = ContextVar("template_store", default=None)


@contextmanager
def template_store(client: Any) -> Generator[None, None, None]:
    """Use a trusted Mooncake Store client for static templates in this context.

    Enter on both the driver and executors. Keep the client alive for the job.
    The caller owns the client and the lifetime of the published objects.
    """
    root = _StoreRoot(client)
    token = _store.set(root)
    try:
        yield
    finally:
        _store.reset(token)
        root.client = None


def _root(kind: str) -> str | _StoreRoot:
    if kind == "store":
        root = _store.get()
        if root is None:
            raise ValueError("missing template store context")
        return root
    return _directory() if kind == "file" else ""


class TemplateRound(NamedTuple):
    kind: str
    reference: Any
    sources: tuple[WeightRuntimeBindingManifest, ...]
    targets: tuple[WeightRuntimeBindingManifest, ...]


def _directory() -> str:
    return os.environ.get("MC_RESHARD_TEMPLATE_DIR", "")


def _publish_shared(
    root: str | _StoreRoot, value: object, suffix: str = ".plan"
) -> str:
    payload = pickle.dumps(value, protocol=5)
    key = hashlib.sha256(payload).hexdigest()
    if isinstance(root, _StoreRoot):
        name = "reshard/template/" + key + suffix
        if root.client.put(name, payload) != 0 and root.client.get(name) != payload:
            raise RuntimeError("failed to publish transfer template")
        return key
    path = Path(root) / (key + suffix)
    if not path.exists():
        stream = tempfile.NamedTemporaryFile(dir=root, delete=False)
        try:
            with stream:
                stream.write(payload)
            os.replace(stream.name, path)
        finally:
            Path(stream.name).unlink(missing_ok=True)
    return key


def _read(root: str | _StoreRoot, key: str, suffix: str) -> Any:
    if not root or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("invalid shared transfer template reference")
    if isinstance(root, _StoreRoot):
        payload = root.client.get("reshard/template/" + key + suffix)
        if not payload:
            raise ValueError("missing transfer template")
    else:
        payload = (Path(root) / (key + suffix)).read_bytes()
    if hashlib.sha256(payload).hexdigest() != key:
        raise ValueError("transfer template digest mismatch")
    return pickle.loads(payload)


@lru_cache(maxsize=64)
def _load_file(root: str | _StoreRoot, key: str) -> LogicalTransferPlan:
    return _validate_template(_read(root, key, ".plan"))


@lru_cache(maxsize=64)
def _load_ray(reference: Any) -> LogicalTransferPlan:
    return _validate_template(sys.modules["ray"].get(reference))


def _validate_template(logical: object) -> LogicalTransferPlan:
    from .binding import (
        _validate_logical_fragment_snapshots,
        _validate_logical_tensor_snapshots,
    )
    from .validation import _validate_logical_target_coverage

    if (
        not isinstance(logical, LogicalTransferPlan)
        or logical.source_placement is None
        or logical.source_manifest is not None
    ):
        raise ValueError("invalid live transfer template")
    _validate_logical_target_coverage(logical)
    _validate_logical_tensor_snapshots(logical, None)
    _validate_logical_fragment_snapshots(logical, None)
    return logical


def _owner_free(
    bindings: tuple[WeightRuntimeBindingManifest, ...],
) -> tuple[WeightRuntimeBindingManifest, ...]:
    return tuple(
        RuntimeBindingEvidence.from_binding(binding).to_binding()
        if any(fragment.owner is not None for fragment in binding.fragments)
        else binding
        for binding in bindings
    )


def attach_template(
    plan: TransferPlan,
    logical: LogicalTransferPlan,
    sources: tuple[WeightRuntimeBindingManifest, ...],
    targets: tuple[WeightRuntimeBindingManifest, ...],
) -> None:
    root = _store.get() or _directory()
    ray: Any = sys.modules.get("ray")
    if not root and (ray is None or not ray.is_initialized()):
        return
    kind = "store" if isinstance(root, _StoreRoot) else "file" if root else "ray"
    namespace = root or str(ray.get_runtime_context().get_job_id())
    with _publish_lock:
        published = getattr(logical, "_published_template", None)
        if published is None or published[:2] != (kind, namespace):
            reference = _publish_shared(root, logical) if root else ray.put(logical)
            # A slice cannot tell which fragments outside it the full plan uses.
            all_sources_used = sum(
                len(e.fragment_ids) for e in plan.source_executors
            ) == sum(len(b.fragments) for b in sources)
            if all_sources_used and (
                len(logical.source_executors) > 1 or len(logical.target_executors) > 1
            ):
                pieces = {
                    (part.side, part.participant_id): (
                        _publish_shared(root, part, ".part") if root else ray.put(part)
                    )
                    for part in project(logical)
                }
                index = (
                    _publish_shared(root, pieces, ".index") if root else ray.put(pieces)
                )
                reference = _Reference(reference, index)
            published = (kind, namespace, reference)
            object.__setattr__(logical, "_published_template", published)
    state = TemplateRound(
        kind, published[2], _owner_free(sources), _owner_free(targets)
    )
    object.__setattr__(plan, "_template_round", (state, plan.__getstate__()))


class _Reference(NamedTuple):
    full: Any
    index: Any


@lru_cache(maxsize=64)
def _index(root: str | _StoreRoot, ref: Any) -> dict[tuple[str, ParticipantId], Any]:
    return _read(root, ref, ".index") if root else sys.modules["ray"].get(ref)


@lru_cache(maxsize=64)
def _load_local(
    root: str | _StoreRoot, ref: Any, side: str, participant: ParticipantId
) -> ExecutorSlice:
    part = _read(root, ref, ".part") if root else sys.modules["ray"].get(ref)
    if not isinstance(part, ExecutorSlice) or (part.side, part.participant_id) != (
        side,
        participant,
    ):
        raise ValueError("transfer slice identity mismatch")
    object.__setattr__(part, "_checked_layout", [None] * len(part.operations))
    return part


class _PendingPlan(TransferPlan):
    """The reader or sink supplies the local participant after deserialization."""

    def __new__(cls, state: TemplateRound | None = None, **fields: Any) -> TransferPlan:
        # dataclasses.replace supplies full fields, not a deferred round.
        if state is None:
            return TransferPlan(**fields)
        return object.__new__(cls)

    def __init__(self, state: TemplateRound | None = None, **fields: Any):
        object.__setattr__(self, "_round", state)

    def __getattribute__(self, name: str) -> Any:
        if name in TransferPlan.__dataclass_fields__ or name == "_operation_views":
            return getattr(self._full(), name)
        return object.__getattribute__(self, name)

    def _full(self) -> TransferPlan:
        current = vars(self).get("_materialized")
        if current is None:
            current = _restore_all(self._round)
            object.__setattr__(self, "_materialized", current)
        return current

    def __eq__(self, other: object) -> bool:
        return self._full() == (
            other._full() if isinstance(other, _PendingPlan) else other
        )

    def __hash__(self) -> int:
        return hash(self._full())

    def __reduce_ex__(self, protocol: SupportsIndex):
        return restore_round, (self._round,)

    _round: TemplateRound


def for_executor(
    plan: TransferPlan,
    source: WeightPlacementManifest,
    target: WeightPlacementManifest,
    side: str,
    participant: ParticipantId,
) -> TransferPlan:
    from .binding import bind_executor_template

    if not isinstance(plan, _PendingPlan):
        return plan
    if not template_cache_enabled():
        return plan._full()
    state = plan._round
    root = _root(state.kind)
    refs = _index(root, state.reference.index)
    ref = refs.get((side, participant))
    if ref is None:
        return plan._full()
    part = _load_local(root, ref, side, participant)
    if source.digest != part.source_digest or target.digest != part.target_digest:
        raise ValueError("executor placement digest mismatch")
    template = ExecutorTemplate(
        **vars(part), source_placement=source, target_placement=target
    )
    return bind_executor_template(template, state.sources, state.targets)


def restore_round(state: TemplateRound) -> TransferPlan:
    if isinstance(state.reference, _Reference) and template_cache_enabled():
        return _PendingPlan(state)
    return _restore_all(state)


def _restore_all(state: TemplateRound) -> TransferPlan:
    from .binding import _bind_runtime

    ref = (
        state.reference.full
        if isinstance(state.reference, _Reference)
        else state.reference
    )
    if state.kind in ("file", "store"):
        namespace = _root(state.kind)
        logical = _load_file(namespace, ref)
    elif state.kind == "ray":
        ray: Any = sys.modules["ray"]
        namespace = str(ray.get_runtime_context().get_job_id())
        logical = _load_ray(ref)
    else:
        raise ValueError("unknown transfer template transport")
    object.__setattr__(
        logical, "_published_template", (state.kind, namespace, state.reference)
    )
    return _bind_runtime(
        logical,
        state.targets,
        state.sources,
        None,
        lightweight=template_cache_enabled(),
    )
