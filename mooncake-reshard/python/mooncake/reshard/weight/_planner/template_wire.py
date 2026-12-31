"""Separate an immutable live-placement template from per-round bindings."""

from __future__ import annotations

import hashlib
import os
import pickle
import sys
import tempfile
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

from ..manifest import WeightRuntimeBindingManifest
from .._template import template_cache_enabled
from .attestation import RuntimeBindingEvidence
from .bound_contracts import TransferPlan
from .contracts import LogicalTransferPlan

_publish_lock = threading.RLock()


class TemplateRound(NamedTuple):
    kind: str
    reference: Any
    sources: tuple[WeightRuntimeBindingManifest, ...]
    targets: tuple[WeightRuntimeBindingManifest, ...]


def _directory() -> str:
    return os.environ.get("MC_RESHARD_TEMPLATE_DIR", "")


def _publish_file(root: str, logical: LogicalTransferPlan) -> str:
    payload = pickle.dumps(logical, protocol=5)
    key = hashlib.sha256(payload).hexdigest()
    path = Path(root) / (key + ".plan")
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                stream.write(payload)
                stream.close()
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
    return key


@lru_cache(maxsize=64)
def _load_file(root: str, key: str) -> LogicalTransferPlan:
    if not root or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("invalid shared transfer template reference")
    payload = (Path(root) / (key + ".plan")).read_bytes()
    if hashlib.sha256(payload).hexdigest() != key:
        raise ValueError("transfer template digest mismatch")
    return _validate_template(pickle.loads(payload))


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
    root = _directory()
    ray: Any = sys.modules.get("ray")
    if not root and (ray is None or not ray.is_initialized()):
        return
    kind = "file" if root else "ray"
    namespace = root or str(ray.get_runtime_context().get_job_id())
    with _publish_lock:
        published = getattr(logical, "_published_template", None)
        if published is None or published[:2] != (kind, namespace):
            reference = _publish_file(root, logical) if root else ray.put(logical)
            published = (kind, namespace, reference)
            object.__setattr__(logical, "_published_template", published)
    state = TemplateRound(
        kind, published[2], _owner_free(sources), _owner_free(targets)
    )
    object.__setattr__(plan, "_template_round", (state, plan.__getstate__()))


def restore_round(state: TemplateRound) -> TransferPlan:
    from .binding import _bind_runtime

    if state.kind == "file":
        namespace = _directory()
        logical = _load_file(namespace, state.reference)
    elif state.kind == "ray":
        ray: Any = sys.modules["ray"]
        namespace = str(ray.get_runtime_context().get_job_id())
        logical = _load_ray(state.reference)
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
